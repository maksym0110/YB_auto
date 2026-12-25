#!/usr/bin/env python3
"""Offline transport tests for the shared QC 0.9.7 pipeline, using real media."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('qc_runner_test', HERE / 'run_qc.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    work = p.parse_args().work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
    env.pop('ARK_API_KEY', None)
    checks = []
    def check(name, condition):
        assert condition, name
        checks.append(name)
    def cli(name, inputs, extra=()):
        out = work / name
        proc = subprocess.run([sys.executable, str(HERE / 'run_qc.py'), *map(str, inputs),
            '--out', str(out), *extra], env=env, capture_output=True, text=True, timeout=120)
        (work / (name + '.log')).write_text(proc.stdout + proc.stderr, encoding='utf-8')
        return proc.returncode, json.loads((out / 'summary.json').read_text())
    check('verified official vendor', runner.verify_vendor()['qc_version'] == '0.9.7')
    fixture = work / 'fixtures' / 'synthetic'
    for folder in runner.PACKAGE_DIRS: (fixture / folder).mkdir(parents=True)
    recon = fixture / 'model_3d/reconstruction'; recon.mkdir()
    original = fixture / 'target/original.mp4'
    ffmpeg = shutil.which('ffmpeg')
    subprocess.run([ffmpeg, '-v', 'error', '-f', 'lavfi', '-i',
        'testsrc2=size=640x360:rate=24:duration=0.5', '-c:v', 'libx264', '-preset',
        'ultrafast', '-threads', '1', str(original)], check=True, timeout=60)
    shutil.copy2(original, fixture / 'white_model/blendervid.mp4')
    subprocess.run([ffmpeg, '-v', 'error', '-i', str(original), '-filter_complex',
        '[0:v]split[a][b];[a][b]vstack[v]', '-map', '[v]', '-c:v', 'libx264',
        '-preset', 'ultrafast', '-threads', '1', str(fixture / 'comparison/comparison.mp4')], check=True, timeout=60)
    runner.write_json(fixture / 'meta/meta.json', {'fps': 24, 'frames': 12,
        'frame_start': 1, 'frame_end': 12})
    runner.write_json(recon / 'scene.json', {'scene': {'props': {'frame_start': 1, 'frame_end': 12},
        'render': {'fps': 24, 'fps_base': 1}}, 'objects': [], 'meshes': {}, 'cameras': {}})
    (recon / 'reconstruct.py').write_text("raise RuntimeError('UNREVIEWED_SCRIPT_EXECUTED')\n")
    (fixture / 'model_3d/synthetic.blend').write_bytes(b'SYNTHETIC_NOT_NATIVE')
    packages = []
    for name, prefix in [('synthetic', ''), ('wrapped', 'unexpected/')]:
        target = work / (name + '.zip')
        with ZipFile(target, 'w') as z:
            for f in fixture.rglob('*'):
                if f.is_file(): z.write(f, prefix + f.relative_to(fixture).as_posix())
        packages.append(target)
    unsafe = work / 'unsafe.zip'
    with ZipFile(unsafe, 'w') as z: z.writestr('../escape.txt', 'bad')
    checksums = {p.name: runner.sha256(p) for p in packages}
    code, summary = cli('batch', [unsafe, *packages])
    check('batch keeps processing', len(summary['items']) == 3)
    check('unsafe zip is rejected safely', summary['items'][0]['status'] == 'incomplete')
    check('invalid declared scene fails official gates', summary['items'][1]['status'] == 'failed')
    item = summary['items'][1]
    raw = json.loads((Path(item['report_dir']) / 'raw.qc.json').read_text())
    check('current version', raw['qc_version'] == '0.9.7')
    check('actual video probe', raw['layers']['probe']['videos']['source']['width'] == 640)
    check('actual pixel probe', raw['layers']['pixel']['available'])
    check('new layers run', {'footage', 'alignment'} <= raw['layers'].keys())
    check('no legacy acceptance overlay', 'acceptance' not in raw['layers'])
    check('unreviewed script never executed', 'UNREVIEWED_SCRIPT_EXECUTED' not in (Path(item['report_dir']) / 'worker.log').read_text())
    check('machine makes no paid visual request', not raw['reviewed_by_vlm'])
    sys.path.insert(0, str(HERE / 'vendor'))
    from qc import score
    l = raw['layers']
    expected = score.run(l['probe'], l['effective_resolution'], l['geometry'], l['vlm'], l['pixel'], l['manifest'], l['footage'])
    check('official scoring unchanged', all(raw[k] == v for k, v in expected.items()))
    wrapped = json.loads((Path(summary['items'][2]['report_dir']) / 'raw.qc.json').read_text())
    check('unexpected root remains failure', wrapped['fatal'] and any(f['id'] == 'package_structure' for f in wrapped['findings']))
    code, inspected = cli('inspect', [packages[0]], ['--inspect-only'])
    check('inspect produces no QC pass', code == 2 and inspected['items'][0]['status'] == 'incomplete')
    check('source files preserved', checksums == {p.name: runner.sha256(p) for p in packages})
    if os.name != 'nt':
        sleeper = work / 'slow-ffmpeg'
        sleeper.write_text('#!' + sys.executable + '\nimport time\ntime.sleep(30)\n')
        sleeper.chmod(0o755)
        start = time.monotonic()
        code, timed = cli('timeout', [packages[0]], ['--ffmpeg', str(sleeper), '--clip-timeout', '2'])
        check('whole-worker timeout is incomplete', code == 2 and timed['items'][0]['status'] == 'incomplete')
        check('whole-worker timeout bounded', time.monotonic() - start < 10)
    result = {'passed_checks': len(checks), 'checks': checks, 'qc_version': '0.9.7',
              'native_blender_executed': False, 'vlm_requests_sent': False}
    runner.write_json(work / 'test-results.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
