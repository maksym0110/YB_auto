"""Run the supplied cadence repair once, in a copy, before a fresh QC run."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
VIDEOS = ('target/original.mp4', 'white_model/blendervid.mp4', 'comparison/comparison.mp4')


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def needed(raw: dict) -> bool:
    rate = raw.get('layers', {}).get('pixel', {}).get('frame_rate', {})
    return rate.get('converted') is True or any(
        f.get('id') == 'frame_rate_converted' for f in raw.get('findings', ()))


def verify_tool() -> dict:
    provenance = json.loads((SCRIPT_DIR.parent / 'references/fps-restore.json').read_text(encoding='utf-8'))
    if sha256(SCRIPT_DIR / 'fps_restore.py') != provenance['sha256']:
        raise ValueError('重复帧修复脚本缺失或摘要不符，请重新安装完整版本')
    return provenance


def approved_scripts(clip: Path, approved: set[str]):
    scripts = list(clip.rglob('*.py'))
    if not scripts or any(p.is_symlink() or sha256(p) not in approved for p in scripts):
        raise ValueError('恢复脚本尚未全部审查，未执行重复帧修复')


def restore(clip: Path, output: Path, cfg: dict) -> dict:
    """The enclosing isolated QC worker supplies the whole-process-tree timeout."""
    result = {'status': 'incomplete', 'attempts': 1, 'source_copy': str(clip)}
    try:
        provenance = verify_tool()
        result['tool_sha256'] = provenance['sha256']
        if not cfg.get('native') or not cfg.get('rebuild') or not cfg.get('blender'):
            raise ValueError('需要配套 Blender，并先审查批准恢复脚本，才能同步修复视频、工程和 JSON')
        approved = set(cfg.get('approved_script_sha256', ()))
        approved_scripts(clip, approved)
        required = (*VIDEOS, 'model_3d/reconstruction/scene.json',
                    'model_3d/reconstruction/reconstruct.py', 'meta/meta.json')
        missing = [name for name in required if not (clip / name).is_file()]
        if missing or not list((clip / 'model_3d').glob('*.blend')):
            raise ValueError('缺少同步修复需要的文件：' + '、'.join(missing or ['model_3d/*.blend']))
        repaired = output / 'fps-restored' / clip.name
        repaired.parent.mkdir(parents=True, exist_ok=True)
        report = output / 'fps-restore-report.json'
        log = output / 'fps-restore.log'
        # Keep the user's algorithm intact: no forced period/phase, --fast or
        # --skip-verify. Ambiguous/static footage must not be blindly shortened.
        command = [sys.executable, str(SCRIPT_DIR / 'fps_restore.py'), str(clip),
                   str(repaired), '--blender', cfg['blender'], '--report', str(report)]
        env = {**os.environ, 'PYTHONUTF8': '1'}
        tool_dirs = [str(Path(cfg[k]).parent) for k in ('ffmpeg', 'ffprobe') if cfg.get(k)]
        env['PATH'] = os.pathsep.join(dict.fromkeys([*tool_dirs, env.get('PATH', '')]))
        result.update(report=str(report), log=str(log))
        with log.open('wb') as stream:
            proc = subprocess.run(command, cwd=output, env=env, stdin=subprocess.DEVNULL,
                                  stdout=stream, stderr=subprocess.STDOUT)
        result['returncode'] = proc.returncode
        evidence = json.loads(report.read_text(encoding='utf-8')) if report.is_file() else {}
        if proc.returncode != 0 or evidence.get('ok') is not True:
            detail = log.read_text(encoding='utf-8', errors='replace')[-1800:]
            raise ValueError('重复帧自动修复未完成：' + detail.strip())
        if not all(evidence.get('videos', {}).get(name, {}).get('ok') is True for name in VIDEOS):
            raise ValueError('重复帧修复未完成三路视频同步核对')
        approved_scripts(repaired, approved)
        result.update(status='repaired', checked_clip=str(repaired),
                      frames_before=evidence.get('frames_old'), frames_after=evidence.get('frames_new'),
                      fps_before=evidence.get('fps_old'), fps_after=evidence.get('fps_new'),
                      warnings=evidence.get('warnings', []))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        result['reason'] = str(exc)
    return result
