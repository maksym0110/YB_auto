#!/usr/bin/env python3
"""Explicitly provision the official local person-mask model for QC.

QC itself never downloads weights. This command only writes into an external
model directory selected by the operator, and never installs Python packages.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import urlparse
from urllib.request import urlopen
import uuid


SKILL_DIR = Path(__file__).resolve().parent.parent
MODEL_NAME = 'torchvision.maskrcnn_resnet50_fpn_v2.COCO_V1'


def official_model():
    try:
        from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights
    except (ImportError, RuntimeError) as exc:
        raise ValueError('请先在当前 Python 环境安装 requirements-vision.txt，再运行模型准备命令') from exc
    url = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1.url
    parts = urlparse(url)
    if parts.scheme != 'https' or parts.hostname != 'download.pytorch.org':
        raise ValueError('当前 TorchVision 注册表中的模型地址不是预期的 PyTorch 官方 HTTPS 地址')
    filename = Path(parts.path).name
    match = re.search(r'-([a-f0-9]{8,64})\.pth$', filename)
    if not match:
        raise ValueError('官方模型文件名缺少可校验的 SHA-256 前缀')
    return {'name': MODEL_NAME, 'url': url, 'filename': filename,
            'sha256_prefix': match.group(1)}


def sha256(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def prepare(output, *, spec=None):
    output = Path(output).expanduser().resolve()
    if output.is_relative_to(SKILL_DIR.resolve()):
        raise ValueError('模型目录请放在技能目录之外，避免把大权重文件打进技能安装包')
    spec = official_model() if spec is None else spec
    output.mkdir(parents=True, exist_ok=True)
    target = output / spec['filename']
    if target.is_symlink():
        raise ValueError('目标模型不能是符号链接，请选择普通文件目录')
    reused = target.exists()
    if reused:
        if not target.is_file() or not sha256(target).startswith(spec['sha256_prefix']):
            raise ValueError('同名模型已存在但校验不符；请核对该文件或改用新的模型目录，不会覆盖现有文件')
    else:
        temporary = output / ('.' + target.name + '-' + uuid.uuid4().hex + '.partial')
        try:
            with urlopen(spec['url'], timeout=60) as response, temporary.open('xb') as stream:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    stream.write(chunk)
            if not sha256(temporary).startswith(spec['sha256_prefix']):
                raise ValueError('下载的模型校验失败，未安装；请检查网络后重新运行')
            # Exclusive creation also prevents a second concurrent preparation
            # process from replacing a model written after the existence check.
            with temporary.open('rb') as source, target.open('xb') as destination:
                shutil.copyfileobj(source, destination, 1024 * 1024)
        finally:
            temporary.unlink(missing_ok=True)
    result = {**spec, 'weights': str(target), 'sha256': sha256(target),
              'bytes': target.stat().st_size, 'reused': reused,
              'set_environment': {'VMP_QC_PERSON_WEIGHTS': str(target)}}
    evidence = target.with_suffix(target.suffix + '.json')
    evidence.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='技能目录之外的本地模型目录')
    args = parser.parse_args(argv)
    try:
        result = prepare(args.out)
    except (OSError, ValueError) as exc:
        print('模型准备未完成：' + str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print('请把输出的 weights 路径设置为环境变量 VMP_QC_PERSON_WEIGHTS，再运行自检。')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
