#!/usr/bin/env python3
"""Make a finished shot ZIP and check it, in one go. 一步完成打包和自检。

    python make_package.py  WORK  [--source original.mp4] [--white-model white.mp4] [--name p0a1b2c3d_t001-1] [--repair]

WORK is the .blend, the shot's folder or an earlier ZIP. Without it the tool asks. It runs the two skills beside it as they are:
white-model-reference-pack makes the package and white-model-script-qc checks it, the same check the site runs on an upload.
What only the tasker knows (which person in the video each character is) is asked, never guessed.
The ZIP to upload is written to "ready", and only when the check passed.
"""
from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
PACK = HERE / 'white-model-reference-pack' / 'scripts' / 'run.py'
CHECK = HERE / 'white-model-script-qc' / 'scripts' / 'run_qc.py'
META = 'meta/meta.json'
NAME_RE = re.compile(r'[a-z0-9]+(?:_[a-z0-9]+)*-\d+')


class Stop(Exception):
    """Something the tasker has to put right; its text is all they see."""


def say(zh, en):
    print(f'{zh}\n  {en}', flush=True)


def ask(zh, en):
    try:
        return input(f'{zh}\n  {en}\n> ').strip().strip('"').strip()
    except EOFError:
        raise Stop('需要输入，但没有可以输入的窗口。\n  This needs an answer, but there is no window to type in.') from None


def run(args):
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1'}
    # stdin closed: Blender and ffmpeg would otherwise eat the start of the next answer typed
    return subprocess.run([sys.executable, *map(str, args)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding='utf-8', errors='replace', env=env, check=False)


def check_setup():
    if sys.version_info < (3, 11):
        raise Stop('需要 Python 3.11 或更新版本。\n  Python 3.11 or newer is needed.')
    if any(importlib.util.find_spec(m) is None for m in ('numpy', 'zstandard')):
        raise Stop('缺少组件，请先运行下面这行，再重试：\n  Parts are missing. Run this line, then try again:\n'
                   f'  "{sys.executable}" -m pip install -r "{HERE / "requirements.txt"}"')


def split_name(text):
    """'p1_t001-1-repair.zip' → ('p1_t001-1', True)"""
    base = re.sub(r'(\.zip|\.blend)$', '', Path(text).name, flags=re.I)
    repair = base.endswith('-repair')
    return (base[:-7] if repair else base), repair


def pack(work, name, out, options):
    """Run the pack skill; the ZIP it made"""
    args = [PACK, 'pack', work, '--id', name, '--out', out]
    for key, value in options.items():
        if value:
            args += [f'--{key}', value]
    done = run(args)
    result = {}
    for line in reversed(done.stdout.splitlines()):
        if line.startswith('{'):
            try:
                result = json.loads(line)
                break
            except ValueError:
                continue
    if done.returncode or not result.get('package'):
        why = result.get('reasons') or done.stdout.strip().splitlines()[-3:]
        raise Stop('打包没有成功：\n  Packing did not work:\n' + '\n'.join(f'  - {x}' for x in why))
    return Path(result['package'])


# Already compressed: stored as they are, not deflated again (deflating a video costs time and saves nothing)
STORED = {'.mp4', '.mov', '.m4v', '.mkv', '.avi', '.webm', '.jpg', '.jpeg', '.png', '.webp', '.zip', '.7z', '.rar', '.zst'}


def rewrite(source, target, links=None):
    """Copy a package with its five folders at the ZIP's root (the pack skill puts them in one folder), adding links to meta.json"""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix('.part')
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(part, 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as new:
        meta = next((n for n in old.namelist() if n == META or n.endswith('/' + META)), None)
        if meta is None:
            raise Stop('包里没有 meta/meta.json。\n  The package has no meta/meta.json.')
        prefix = meta[:-len(META)]
        for item in old.infolist():
            if item.is_dir() or not item.filename.startswith(prefix):
                continue
            name = item.filename[len(prefix):]
            if name == META and links:
                data = json.loads(old.read(item).decode('utf-8-sig'))
                data['actor_links'] = links
                new.writestr(name, json.dumps(data, ensure_ascii=False, indent=2))
                continue
            info = zipfile.ZipInfo(name, item.date_time)
            # a ZipInfo does not take the archive's own setting
            info.compress_type = zipfile.ZIP_STORED if Path(name).suffix.lower() in STORED else zipfile.ZIP_DEFLATED
            with old.open(item) as src, new.open(info, 'w', force_zip64=True) as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
    part.replace(target)
    return target


def remove(path):
    """Delete a file or folder; a failure only leaves it behind"""
    try:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            path.unlink()
    except OSError:
        pass


def check(package, out, blender):
    """Run the QC skill: what it answered, what it failed the package on, and the characters it found"""
    args = [CHECK, package, '--mode', 'machine', '--native', '--out', out]
    if blender:
        args += ['--blender', blender]
    done = run(args)
    try:
        item = json.loads((out / 'summary.json').read_text(encoding='utf-8'))['items'][0]
    except (OSError, ValueError, KeyError, IndexError):
        raise Stop('自检没有跑完：\n  The check did not finish:\n  ' + '\n  '.join(done.stdout.strip().splitlines()[-3:])) from None
    try:
        raw = json.loads((Path(item['report_dir']) / 'raw.qc.json').read_text(encoding='utf-8'))
    except (OSError, ValueError, KeyError):
        raw = {}
    fails = [f for f in raw.get('findings', []) if f.get('level') == 'fail']
    characters = sorted((((raw.get('layers') or {}).get('geometry')) or {}).get('characters') or {})
    return item, fails, characters


def ask_people(characters):
    say(f'场景里有 {len(characters)} 个角色。请逐个写出它对应原片里的哪个人（例如：红衣女人、左边的男人）。',
        f'The scene has {len(characters)} character(s). For each, say who it is in the original video (for example: woman in red, man on the left).')
    links = {}
    for name in characters:
        while True:
            who = ask(f'角色 {name} 是谁？', f'Who is {name}?')
            if who and who not in links.values():
                links[name] = who
                break
            say('不能留空，也不能和前面的重复。', 'It cannot be empty or the same as one before.')
    return links


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Make a finished shot ZIP and check it. 一步完成打包和自检。')
    parser.add_argument('work', nargs='?', help='.blend, shot folder or earlier ZIP · 工程、镜头文件夹或旧 ZIP')
    parser.add_argument('--source', help='original video · 原片')
    parser.add_argument('--white-model', help='white-model video; rendered from the .blend when left out · 白模视频，不给就从工程渲染')
    parser.add_argument('--name', help='ZIP name shown on the shot · 镜头上显示的 ZIP 名')
    parser.add_argument('--repair', action='store_true', help='this is a fix (-repair) · 返修')
    parser.add_argument('--out', help='output folder · 输出目录')
    parser.add_argument('--scene', help='scene name, when the .blend has several · 工程有多个场景时指定')
    parser.add_argument('--blender', help='blender program, when it is not found by itself · 找不到 Blender 时指定')
    ns = parser.parse_args()
    check_setup()

    work = Path(ns.work or ask('请输入 .blend、镜头文件夹或旧 ZIP 的位置（可以拖进来）：', 'Where is the .blend, the shot folder or the earlier ZIP? (you can drag it in)')).expanduser().resolve()
    if not work.exists():
        raise Stop(f'找不到：{work}\n  Not found: {work}')
    name, repair = split_name(ns.name or work.name)
    while not NAME_RE.fullmatch(name):
        name, repair = split_name(ask('请输入镜头上显示的 ZIP 名（例如 p0a1b2c3d_t001-1）：', 'Type the ZIP name shown on the shot (for example p0a1b2c3d_t001-1):'))
    repair = repair or ns.repair
    source = ns.source
    if work.suffix.lower() == '.blend' and not source and not (work.parent / 'target').is_dir() and not (work.parent.parent / 'target').is_dir():
        source = ask('请输入原片视频的位置（可以拖进来）：', 'Where is the original video? (you can drag it in)')

    # never beside the work: the pack skill refuses to write inside the folder it reads
    out = Path(ns.out).expanduser().resolve() if ns.out else Path.home() / 'Model3D-packages' / name
    if out.is_relative_to(work if work.is_dir() else work.parent):
        raise Stop('输出目录不能放在工程所在的文件夹里，请用 --out 换一个位置。\n  The output folder cannot be inside the folder of the work. Choose another with --out.')
    temp = out / f'work-{datetime.datetime.now():%Y%m%d-%H%M%S}'
    temp.mkdir(parents=True)

    say('1/2 正在打包，请稍等…', 'Packing, please wait…')
    made = pack(work, name, temp / 'pack', {'source': source, 'white-model': ns.white_model, 'scene': ns.scene, 'blender': ns.blender})
    package = rewrite(made, temp / f'{name}.zip')
    say('2/2 正在自检…', 'Checking…')
    item, fails, characters = check(package, temp / 'check-1', ns.blender)
    if characters and any(f['id'] == 'actor_links' for f in fails):
        package = rewrite(package, temp / 'named' / f'{name}.zip', ask_people(characters))
        say('正在重新自检…', 'Checking again…')
        item, fails, _ = check(package, temp / 'check-2', ns.blender)

    if not characters and any(f['id'] == 'actor_links' for f in fails):
        say('自检在场景里没有认出任何角色：请确认角色是用平台提供的基础模型做的。', 'The check recognised no character in the scene: make sure the characters are built from the base model the site provides.')

    # the same rule as the site's (modules/qc checkUpload): every machine rule passed
    if item.get('machine_status') != 'passed':
        # the check's report stays (it is printed below); the full copies of the package go
        for extra in (temp / 'pack', temp / 'named', temp / f'{name}.zip'):
            remove(extra)
        why = [f"{f['id']}：{f['msg']}" for f in fails] or item.get('reasons') or item.get('incomplete_reasons') or ['?']
        raise Stop(f"自检没有通过（得分 {item.get('score')}），请先修改再重试，不要上传：\n  The check failed (score {item.get('score')}). Fix this and run it again; do not upload yet:\n"
                   + '\n'.join(f'  - {x}' for x in why) + f'\n  {item.get("report_dir", "")}')
    # the check may have mended the package (missing declarations, repeated frames) in a copy: what passed is that copy
    mended = (item.get('corrected_package') or {}).get('path')
    ready = rewrite(Path(mended) if mended else package, out / 'ready' / f"{name}{'-repair' if repair else ''}.zip")
    # the work folder held 3-4 full copies of the package: only the ready one is needed now
    remove(temp)
    print('')
    say(f"自检通过，得分 {item.get('score')}。请上传这个 ZIP：", f"Passed, score {item.get('score')}. Upload this ZIP:")
    print(f'  {ready}')
    notes = [str(x) for x in item.get('reasons', [])]
    if notes:
        say('可以上传；有空请看看这些提醒：', 'Fine to upload; worth a look when you can:')
        print('\n'.join(f'  - {x[:200]}' for x in notes))
    return 0


if __name__ == '__main__':
    try:
        code = main()
    except Stop as stop:
        print(f'\n{stop}', flush=True)
        code = 1
    except KeyboardInterrupt:
        code = 1
    sys.exit(code)
