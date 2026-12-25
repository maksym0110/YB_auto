"""Portable orchestration for the shared QC modules derived from 0.9.4.

Process isolation, offline loading, verified declaration supplementation and
report transport live here. Versioned policy changes are recorded in provenance.
All measurements, thresholds and scoring are provided by the shared modules.
Each invocation must run in its own worker process.
"""
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
from fractions import Fraction
import re
import shutil
import subprocess
import tempfile
import time
import zipfile

QC_VERSION = '0.9.7'
LAYERS = {'manifest', 'probe', 'effective_resolution', 'footage',
          'geometry', 'pixel', 'alignment', 'vlm'}


def _sha_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def supplement_declarations(clip, modules, probe, pixel, effective, alignment):
    """Reuse upstream evidence, adding missing declarations in a disposable copy."""
    config = modules['config']
    path = clip / config.P_META
    result = {'status': 'unchanged', 'fields': [], 'changes': [], 'reasons': []}
    try:
        before = path.read_bytes()
        meta = json.loads(before)
        if not isinstance(meta, dict):
            return result
        scene = modules['geom'].Scene(config.scene_json_path(clip))
        characters = scene.characters()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result['reasons'].append(f'声明未补写：无法读取工程或资料（{type(exc).__name__}）')
        return result
    updates = {}
    if not any(meta.get(key) for key in config.ACTOR_LINK_KEYS):
        try:
            proposal = modules['actorlink'].propose(clip)
            result['actor_proposal'] = proposal
            if proposal['confidence'] == 'high' and proposal['links']:
                updates['actor_links'] = proposal['links']
            else:
                result['reasons'].extend(proposal.get('problems') or ['人物对应关系尚不能确定'])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            result['reasons'].append(f'人物对应关系未补写：{type(exc).__name__}')

    # This is the delivered original.mp4's zero-based frame index, never an
    # invented absolute frame number in the source movie. Equal duration alone
    # is insufficient: require paired stream timing and the existing sampled
    # alignment/stitch evidence for the very same frame convention.
    videos = probe.get('videos') or {}
    try:
        count = scene.frame_end - scene.frame_start + 1
        rate = float(scene.fps)
        timing_ok = count > 0 and all(
            (v := videos[key]) and not v.get('error') and v.get('nb_frames') == count
            and abs(float(Fraction(v['r_frame_rate'])) - rate) <= max(1., rate) * 1e-6
            and Fraction(v['r_frame_rate']) == Fraction(v['avg_frame_rate'])
            for key in ('source', 'white_model', 'comparison'))
        measured = alignment.get('characters') or {}
        paired = bool(characters) and set(characters) == set(measured) and all(
            item.get('conclusive') and item.get('mean_iou', -1) >= modules['align'].IOU_MIN
            for item in measured.values())
        timing_ok = timing_ok and paired and (pixel.get('stitch') or {}).get('ok') is True
    except (KeyError, ValueError, TypeError, ZeroDivisionError):
        timing_ok = False
    needs_timing = (not any(meta.get(k) not in (None, '') for k in config.FPS_KEYS)
                    or not any(meta.get(k) is not None for k in config.FRAME_MAP_KEYS)
                    or not ((meta.get('frame_start') is not None and meta.get('frame_end') is not None)
                            or meta.get('frames')))
    if timing_ok:
        # Preserve all existing declarations, including alternative spellings.
        if not any(meta.get(k) not in (None, '') for k in config.FPS_KEYS):
            updates['fps'] = scene.doc['fps']
            if meta.get('fps_base') is None:
                updates['fps_base'] = scene.doc['fps_base'] or 1.
        if not ((meta.get('frame_start') is not None and meta.get('frame_end') is not None)
                or meta.get('frames')):
            for key, value in (('frame_start', scene.frame_start), ('frame_end', scene.frame_end)):
                if meta.get(key) is None:
                    updates[key] = value
        if not any(meta.get(k) is not None for k in config.FRAME_MAP_KEYS):
            updates['source_frames_0based'] = [0, count - 1]
            result['frame_mapping_basis'] = {
                'source': str(config.P_SOURCE), 'scene_frame_start': scene.frame_start,
                'scene_frame_end': scene.frame_end, 'source_index_base': 0,
                'paired_stream_frames': count, 'fps': rate,
                'evidence': '三路帧数及恒定帧率一致，对比内容与同序号代表帧人物匹配已核对'}
    elif needs_timing:
        result['reasons'].append('帧对应关系尚未确定：需要工程与三路视频的帧数、帧率及代表帧对应证据')

    # Symmetric source padding has already been measured by the original
    # effective-resolution layer. Do not guess a crop or a render transform.
    padding = effective.get('padding') or {}
    source = videos.get('source') or {}
    rx, ry = scene.doc.get('resolution') or (None, None)
    same_aspect = (rx and ry and source.get('width') and source.get('height')
                   and abs(rx / ry - source['width'] / source['height'])
                   <= .01 * source['width'] / source['height'])
    if (same_aspect and not any(meta.get(k) for k in config.PADDING_KEYS)
            and (padding.get('x') or padding.get('y'))):
        x, y = padding.get('x', 0), padding.get('y', 0)
        if type(x) is int and type(y) is int and x >= 0 and y >= 0:
            updates['padding'] = {'left': x // 2, 'right': x - x // 2,
                                  'top': y // 2, 'bottom': y - y // 2,
                                  'unit': 'source_pixels', 'source': 'qc.effres ' + QC_VERSION}
    if not updates:
        return result
    meta.update(updates)
    after = (json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    path.write_bytes(after)
    old_sha, new_sha = hashlib.sha256(before).hexdigest(), hashlib.sha256(after).hexdigest()
    result.update(status='applied', fields=list(updates), changes=[
        {'path': str(config.P_META), 'before_sha256': old_sha, 'sha256': new_sha}])
    # Refresh only exact, previously correct hash references to the changed
    # metadata. Never repair a pre-existing unrelated hash mismatch.
    for rel in modules['manifest'].HASH_MANIFESTS:
        checksum = clip / rel
        if checksum.is_file():
            text = checksum.read_text(encoding='utf-8')
            updated = re.sub(r'^' + old_sha + r'(\s+\*?meta/meta\.json\s*)$',
                             lambda m: new_sha + m[1], text, flags=re.M)
            if updated != text:
                previous = _sha_file(checksum)
                checksum.write_text(updated, encoding='utf-8')
                result['changes'].append({'path': rel, 'before_sha256': previous, 'sha256': _sha_file(checksum)})
    return result


def write_supplemented_zip(source, clip, output, supplement, *, prefix=''):
    """Emit actual corrected bytes; all other archive entries are copied intact."""
    if supplement.get('status') != 'applied':
        return None
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    created = False
    changes = {prefix + c['path']: c for c in supplement['changes']}
    try:
        with zipfile.ZipFile(source) as original, zipfile.ZipFile(output, 'x') as target:
            created = True
            names = [i.filename for i in original.infolist()]
            if len(names) != len(set(names)) or not changes.keys() <= set(names):
                raise ValueError('补写包的目录条目与原包不一致')
            target.comment = original.comment
            for entry in original.infolist():
                if entry.filename in changes:
                    change = changes[entry.filename]
                    if hashlib.sha256(original.read(entry)).hexdigest() != change['before_sha256']:
                        raise ValueError('补写前的资料内容已变化')
                    content = (Path(clip) / change['path']).read_bytes()
                    if hashlib.sha256(content).hexdigest() != change['sha256']:
                        raise ValueError('补写后的资料内容已变化')
                    target.writestr(entry, content)
                else:
                    with original.open(entry) as inp, target.open(entry, 'w') as out:
                        shutil.copyfileobj(inp, out, 1024**2)
        verify_supplemented_zip(source, output, supplement, prefix=prefix)
        return {'file': output.name, 'sha256': _sha_file(output), 'bytes': output.stat().st_size,
                'prefix': prefix, 'changes': supplement['changes']}
    except BaseException:
        if created:
            output.unlink(missing_ok=True)
        raise


def verify_supplemented_zip(source, target, supplement, *, prefix=''):
    """Prove that no engineering or media bytes were changed by supplementation."""
    allowed = {'meta/meta.json', 'meta/checksums.sha256', 'model_3d/reconstruction/checksums.sha256'}
    changes = {prefix + row['path']: row for row in supplement['changes']}
    if (not changes or len(changes) != len(supplement['changes'])
            or any(row['path'] not in allowed for row in changes.values())
            or prefix + 'meta/meta.json' not in changes):
        raise ValueError('补写范围无效')
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(target) as new:
        names, new_names = old.namelist(), new.namelist()
        if len(names) != len(set(names)) or len(new_names) != len(set(new_names)) or set(names) != set(new_names):
            raise ValueError('补写包存在增删或重复文件')
        old_meta = json.loads(old.read(prefix + 'meta/meta.json'))
        new_meta = json.loads(new.read(prefix + 'meta/meta.json'))
        keys = {'actor_links', 'fps', 'fps_base', 'frame_start', 'frame_end', 'source_frames_0based', 'padding'}
        differences = {k for k in old_meta.keys() | new_meta.keys()
                       if old_meta.get(k) != new_meta.get(k) or (k in old_meta) != (k in new_meta)}
        if (not differences or not differences <= keys or differences != set(supplement['fields'])
                or any(old_meta.get(k) not in (None, '', [], {}) for k in differences)):
            raise ValueError('补写包覆盖了已有声明或修改了其他资料')
        for name in names:
            with old.open(name) as a, new.open(name) as b:
                ah, bh = hashlib.file_digest(a, 'sha256').hexdigest(), hashlib.file_digest(b, 'sha256').hexdigest()
            if name in changes:
                row = changes[name]
                if (ah, bh) != (row['before_sha256'], row['sha256']):
                    raise ValueError('补写包的声明内容与检测结果不一致')
            elif ah != bh:
                raise ValueError('补写包改变了声明以外的文件')


def report_status(report):
    """Honor the official gates; manual review is allowed by platform policy."""
    if not isinstance(report, dict):
        raise ValueError('交付包检测未完成，请重试检测')
    layers, score = report.get('layers'), report.get('score')
    if (report.get('qc_version') != QC_VERSION or not isinstance(layers, dict)
            or not LAYERS <= layers.keys()
            or any(not isinstance(layers[k], dict) for k in LAYERS - {'vlm'})
            or type(score) not in (int, float) or not math.isfinite(score)
            or not 0 <= score <= 5 or type(report.get('reviewed_by_vlm')) is not bool):
        raise ValueError('交付包检测报告不完整或版本不符，请使用 QC ' + QC_VERSION + ' 重新检测')
    findings = report.get('findings')
    if not isinstance(findings, list) or any(not isinstance(f, dict) for f in findings):
        raise ValueError('交付包检测报告格式无效，请重试检测')
    if any(f.get('id') in {'processing_timeout', 'processing_error'} for f in findings):
        raise ValueError('交付包检测未完成，请重试检测')
    # Do not trust a numeric summary in isolation from the official gate list.
    if (score <= 2 or report.get('fatal') or report.get('hard_reject')
            or report.get('fatals') or report.get('gates')
            or any(f.get('level') == 'fail' for f in findings)):
        return 'failed'
    return 'passed'


@contextmanager
def offline_weights():
    """Let the original segmentation code load only a verified local model."""
    path = Path(os.environ.get('VMP_QC_PERSON_WEIGHTS', '')).expanduser()
    if not path.is_file():
        raise ValueError('未配置本地人物分割权重')
    import torch
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights
    import torchvision.models._api as model_api
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    prefix = re.search(r'-([a-f0-9]{8,64})\.pth$', weights.url)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    expected = os.environ.get('VMP_QC_PERSON_WEIGHTS_SHA256')
    if not prefix or not digest.startswith(prefix[1]) or (expected and digest != expected):
        raise ValueError('本地人物分割模型摘要不符')
    original = model_api.load_state_dict_from_url

    def load_local(url, *args, **kwargs):
        if url != weights.url:
            raise ValueError('检测不能自动下载其他模型')
        return torch.load(path, map_location='cpu', weights_only=True)

    model_api.load_state_dict_from_url = load_local
    threads = int(os.environ.get('VMP_QC_VISION_THREADS', '2'))
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(max(1, threads))
    try:
        yield {'name': 'MaskRCNN_ResNet50_FPN_V2.COCO_V1', 'sha256': digest}
    finally:
        model_api.load_state_dict_from_url = original
        torch.set_num_threads(previous_threads)


def prepare_masks(align, clip, native):
    """Run upstream render/segment into a fresh, isolated cache, when available."""
    result = {'render': '未启用 Blender', 'segmentation': '未执行'}
    if not native:
        return result
    try:
        result['render'] = align.render_clip(clip)
        if not align._paths(clip.name)[0].is_file():
            return result
        with offline_weights() as model:
            result['model'] = model
            result['segmentation_exit_code'] = align._segment_all(clip, 'cpu', None, 1)
            result['segmentation'] = '完成' if align._paths(clip.name)[1].is_file() else '未产生原片分割'
    except Exception as exc:
        # The official align.run reports missing caches as alignment_unverified.
        # Do not substitute another metric or invent a zero IoU for this case.
        result['segmentation'] = f'{type(exc).__name__}: {exc}'
    return result


def run_clip(clip, *, qc_package, output, native=True, do_rebuild=True,
             use_vlm=False, native_timeout=600, blender=None,
             ffmpeg=None, ffprobe=None, prepare_alignment=True):
    """Same layer order/arguments as official cli.run_clip, without fcntl."""
    modules = {name: importlib.import_module(qc_package + '.' + name) for name in
               ('actorlink', 'align', 'catalog', 'config', 'effres', 'footage', 'geom',
                'manifest', 'package', 'pixel', 'probe', 'score', 'vlm')}
    align, config, manifest, score = (modules[x] for x in ('align', 'config', 'manifest', 'score'))
    clip, output = Path(clip), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if output.resolve().is_relative_to(clip.resolve()):
        raise ValueError('检测输出不能位于输入交付包内')
    if config.QC_VERSION != QC_VERSION:
        raise ValueError('QC 源码版本不符')
    previous_find = manifest.find_blender
    previous_run = subprocess.run
    previous_out = config.OUT_DIR, config.JSON_DIR, config.DB_PATH
    previous_env = os.environ.get('BLENDER_BIN')
    if blender:
        os.environ['BLENDER_BIN'] = str(blender)
    if not native:
        manifest.find_blender = lambda: None
    selected = manifest.find_blender()
    commands = []
    issues = []

    def guarded_run(command, *args, **kwargs):
        cmd = [str(v) for v in command]
        is_blender = selected and Path(cmd[0]).resolve() == Path(selected).resolve()
        if is_blender:
            cmd = [cmd[0], '--disable-autoexec', *cmd[1:]]
            kwargs.setdefault('cwd', str(clip))
            kwargs['timeout'] = min(kwargs.get('timeout', native_timeout), native_timeout)
            kwargs['env'] = {**(kwargs.get('env') or os.environ), 'PYTHONDONTWRITEBYTECODE': '1'}
        if Path(cmd[0]).name.lower() in ('ffmpeg', 'ffmpeg.exe') and ffmpeg:
            cmd[0] = str(ffmpeg)
        if Path(cmd[0]).name.lower() in ('ffprobe', 'ffprobe.exe') and ffprobe:
            cmd[0] = str(ffprobe)
        commands.append({'command': cmd, 'timeout': kwargs.get('timeout')})
        try:
            result = previous_run(cmd, *args, **kwargs)
            if result.returncode:
                issues.append({'tool': Path(cmd[0]).name, 'kind': 'tool_exit',
                               'returncode': result.returncode, 'error': f'退出码 {result.returncode}'})
            return result
        except (OSError, subprocess.TimeoutExpired) as exc:
            issues.append({'tool': Path(cmd[0]).name, 'kind': 'execution_exception',
                           'error': str(exc), 'timeout': isinstance(exc, subprocess.TimeoutExpired)})
            raise

    subprocess.run = guarded_run
    started = time.time()
    try:
        # Never use package-provided masks, or masks from an earlier attempt.
        with tempfile.TemporaryDirectory(prefix='qc094-', dir=output) as cache:
            config.OUT_DIR = Path(cache)
            config.JSON_DIR, config.DB_PATH = Path(cache) / 'json', Path(cache) / 'qc.sqlite3'
            mr = manifest.run(clip, do_rebuild)
            pr = modules['probe'].run(clip)
            px = modules['pixel'].run(clip, pr)
            er = modules['effres'].run(clip, pr, px)
            fr = modules['footage'].run(clip, pr, er, mr)
            src = (pr.get('videos') or {}).get('source') or {}
            resolution = (src.get('width'), src.get('height')) if 'error' not in src else None
            gr = modules['geom'].run(clip, (px.get('cuts') or {}).get('all_frames'),
                                     resolution, px.get('step_sad'), er.get('padding'))
            prep = prepare_masks(align, clip, native) if prepare_alignment else {'render': '未请求准备'}
            ar = align.run(clip, resolution, px)
            supplement = supplement_declarations(clip, modules, pr, px, er, ar)
            if supplement['status'] == 'applied':
                supplement['before_findings'] = [f for f in gr['findings']
                    if f.get('id') in {'actor_links', 'mapping_undeclared'}]
                pr = modules['probe'].run(clip)
                scene = modules['geom'].Scene(config.scene_json_path(clip))
                declarations = modules['package'].check(clip, scene, scene.characters(), resolution, er.get('padding'))
                gr['findings'] = [f for f in gr['findings'] if f.get('id') not in
                    {'actor_links', 'mapping_undeclared', 'scene_camera_missing'}] + declarations
                # Reuse the original reconstruction and geometry measurements:
                # only declarations changed, never project/video/script bytes.
                fresh = manifest.run(clip, do_rebuild=False)
                mr['files'], mr['hashes'] = fresh['files'], fresh['hashes']
                mr['findings'] = fresh['findings'] + [f for f in mr['findings']
                    if f.get('id', '').startswith('rebuild_')]
                ar = align.run(clip, resolution, px)
                supplement['rechecked'] = True
                supplement['after_findings'] = declarations
            gr['findings'] += ar.get('findings', [])
            fatal = any(f['id'] in score.FATAL_IDS and f['level'] == 'fail' for f in mr['findings'])
            vr = None
            if use_vlm and not fatal:
                vr = modules['vlm'].run(clip, score.metrics_summary(pr, er, gr, px, mr, fr))
            verdict = score.run(pr, er, gr, vr, px, mr, fr)
            meta = pr.get('meta') or {}
            vendor = next((str(meta[k]) for k in ('vendor', 'supplier', 'annotator', '供应商') if meta.get(k)),
                          clip.resolve().parent.name or 'unknown')
            info = modules['catalog'].lookup(vendor, clip.name, clip, pr.get('meta'))
            report = {'clip_id': clip.name, 'vendor': vendor,
                      **{key: info[key] for key in ('title_en', 'year', 'imdb_id')},
                      'batch': None, 'qc_version': config.QC_VERSION,
                      'source_dir': str(clip.resolve()), 'elapsed_s': round(time.time() - started, 2),
                      **verdict, 'layers': {'manifest': mr, 'probe': pr, 'pixel': px,
                        'effective_resolution': er, 'footage': fr, 'geometry': gr,
                        'alignment': ar, 'vlm': vr}, 'alignment_preparation': prep,
                      'declaration_supplement': supplement}
            return report
    finally:
        subprocess.run = previous_run
        manifest.find_blender = previous_find
        config.OUT_DIR, config.JSON_DIR, config.DB_PATH = previous_out
        if previous_env is None:
            os.environ.pop('BLENDER_BIN', None)
        else:
            os.environ['BLENDER_BIN'] = previous_env
        for name, value in (('commands.json', commands), ('execution-issues.json', issues)):
            (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
