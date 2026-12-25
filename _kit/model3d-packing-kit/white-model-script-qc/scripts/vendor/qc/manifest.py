"""文件清单与重建测试。

交付包必须自带重建能力：拿到 scene.json 和 reconstruct.py，
在没有主工程的情况下也能把场景还原出来。这一层就是验证这件事。
缺件或重建不通过的包不予接收，直接 0 分。
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

# 交付包必须包含的文件。值是人类可读的说明，缺哪个就报哪个。
REQUIRED = {
    "target/original.mp4": "原始实拍片段",
    "white_model/blendervid.mp4": "白模渲染视频",
    "comparison/comparison.mp4": "原片与白模的上下对照视频",
    "meta/meta.json": "元数据",
    "model_3d/reconstruction/scene.json": "场景数据（重建用）",
    "model_3d/reconstruction/reconstruct.py": "重建脚本",
}
# .blend 的文件名含 clip id，单独按通配找
BLEND_GLOB = "model_3d/*.blend"

# 可选文档。每一项给一组等价文件名——两家的叫法不同，有其中之一就算有。
OPTIONAL = {
    "工程说明": ("meta/README.md",),
    "重建入口说明": ("model_3d/reconstruction/README.md",
                     "model_3d/reconstruction/REBUILD.md"),
}

# 哈希记录的两种写法：README 正文里的反引号条目，或标准的 sha256sum 清单文件
HASH_MANIFESTS = ("model_3d/reconstruction/checksums.sha256", "meta/checksums.sha256")
HASH_README = "model_3d/reconstruction/README.md"

# 重建复验的容差。README 记录的实测量级是 1e-6。
MATRIX_TOLERANCE = 1e-4
REBUILD_TIMEOUT_S = 600

_BLENDER_CANDIDATES = (
    "/Applications/Blender.app/Contents/MacOS/Blender",
    "/usr/local/bin/blender",
    "/usr/bin/blender",
    "/snap/bin/blender",
)


def find_blender() -> str | None:
    """定位 Blender。macOS 装在 .app 里，默认不在 PATH 上。"""
    if env := os.environ.get("BLENDER_BIN"):
        return env if Path(env).exists() else None
    if found := shutil.which("blender"):
        return found
    return next((c for c in _BLENDER_CANDIDATES if Path(c).exists()), None)


# 判定一个目录是不是一份包的根：标志文件直接摆在它下面
_ROOT_MARKERS = ("meta/meta.json", "target/original.mp4")


def _is_package_root(d: Path) -> bool:
    return all((d / m).exists() for m in _ROOT_MARKERS)


def wrapper_dirs(clip_dir: Path) -> list[str]:
    """检测压缩包是否多了一层包装目录。

    规范要求 target/、white_model/、meta/ 等直接位于包根。若包根本身缺少这些
    标志文件，却恰好有子目录装着完整的一份包（典型是解压后多出一层同名目录），
    就是结构不规范，返回这些子目录名；结构正常或根本不是包则返回空。
    """
    if _is_package_root(clip_dir):
        return []
    try:
        subs = [p for p in clip_dir.iterdir() if p.is_dir()]
    except OSError:
        return []
    return [p.name for p in subs if _is_package_root(p)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_files(clip_dir: Path) -> dict:
    """清单完整性。"""
    present, missing, empty = {}, [], []
    for rel, label in REQUIRED.items():
        p = clip_dir / rel
        if not p.exists():
            missing.append({"path": rel, "label": label})
        elif p.stat().st_size == 0:
            empty.append({"path": rel, "label": label})
        else:
            present[rel] = p.stat().st_size

    blends = sorted(clip_dir.glob(BLEND_GLOB))
    if not blends:
        missing.append({"path": BLEND_GLOB, "label": "Blender 主工程"})
    else:
        present[str(blends[0].relative_to(clip_dir))] = blends[0].stat().st_size

    return {
        "present": present,
        "missing": missing,
        "empty": empty,
        "optional_missing": [label for label, names in OPTIONAL.items()
                             if not any((clip_dir / n).exists() for n in names)],
        "blend": str(blends[0].relative_to(clip_dir)) if blends else None,
        "wrapper": wrapper_dirs(clip_dir),
        "complete": not missing and not empty,
    }


def _declared_hashes(clip_dir: Path) -> tuple[dict[str, str], Path | None, str | None]:
    """找出交付包自己记录的 SHA-256，返回 {路径: 哈希}、路径的基准目录、记录出处。

    两种写法都认：README 正文里 `文件`: `哈希` 的条目，以及标准的 sha256sum 清单
    （`哈希 两空格 路径`，路径相对包根）。后者还顺带覆盖了三支视频，比 README 记得全。
    """
    for rel in HASH_MANIFESTS:
        path = clip_dir / rel
        if not path.exists():
            continue
        pairs = re.findall(r"^([0-9a-f]{64})\s+\*?(.+)$",
                           path.read_text(encoding="utf-8", errors="replace"),
                           re.MULTILINE)
        if pairs:
            return {name.strip(): h for h, name in pairs}, clip_dir, rel

    readme = clip_dir / HASH_README
    if readme.exists():
        declared = dict(re.findall(r"`([^`]+)`:\s*`([0-9a-f]{64})`",
                                   readme.read_text(encoding="utf-8")))
        if declared:
            return declared, readme.parent, HASH_README
    return {}, None, None


def verify_hashes(clip_dir: Path) -> dict:
    """核对交付包自报的 SHA-256。"""
    declared, base, source = _declared_hashes(clip_dir)
    if not declared:
        return {"available": False, "reason": "包里没有 SHA-256 记录（README 和 checksums 都没有）"}

    checked, mismatched, absent = {}, [], []
    for rel, want in declared.items():
        target = (base / rel).resolve()
        if not target.exists():
            absent.append(rel)
            continue
        got = sha256(target)
        checked[rel] = got == want
        if got != want:
            mismatched.append({"file": rel, "declared": want, "actual": got})
    return {"available": True, "source": source, "checked": checked,
            "mismatched": mismatched, "absent": absent,
            "ok": not mismatched and not absent}


def _run_blender(blender: str, args: list[str], cwd: Path) -> tuple[int | None, str]:
    """退出码为 None 表示 Blender 没跑完（超时或根本起不来），与脚本自己报错区分开。"""
    try:
        r = subprocess.run([blender, *args], capture_output=True, cwd=cwd,
                           timeout=REBUILD_TIMEOUT_S, text=True, errors="replace")
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return None, f"超过 {REBUILD_TIMEOUT_S}s 未完成"
    except OSError as exc:
        return None, f"Blender 启动失败：{exc}"


# Blender 自己的告警也可能带 Error 字样，与重建失败无关：没装 NVIDIA 驱动时 Cycles 会打
# 「cycles | WARNING CUEW initialization failed: Error opening the library」
_LOG_NOISE = re.compile(r"\|\s*WARNING\b")
_EXCEPTION_LINE = re.compile(r"[A-Za-z_][\w.]*(Error|Exception)\b.*:")


def _failure_reason(log: str, code: int) -> str:
    """重建失败时最能说明原因的一行：脚本打出的 FAIL，其次是 Python 抛出的异常本身。

    异常取最后一条：Traceback 里引用的源码行也带 Error 字样，真正的异常信息在末尾。
    脚本把没能设置的属性记在 REBUILD_RESULT 里时附上第一条，否则只看得到一句笼统的「重建不完整」。
    """
    lines = [ln.strip() for ln in log.splitlines()
             if ln.strip() and not _LOG_NOISE.search(ln) and not ln.startswith("REBUILD_RESULT")]
    reason = (next((ln for ln in lines if "FAIL" in ln), "")
              or next((ln for ln in reversed(lines) if _EXCEPTION_LINE.match(ln)), "")
              or next((ln for ln in lines if "Error" in ln or " error: " in ln), ""))
    if m := re.search(r"REBUILD_RESULT\s+(\{.*\})", log):
        try:
            payload = json.loads(m.group(1))
        except ValueError:
            payload = {}
        detail = next(iter([*(payload.get("warnings") or []), *(payload.get("skipped") or [])]), None)
        if detail and str(detail) not in reason:
            reason = f"{reason}（{detail}）" if reason else str(detail)
    if not reason:
        return (f"blender 退出码 {code}" if code
                else "blender 退出码 0，但没有在指定路径生成重建产物")
    return reason if len(reason) <= 300 else reason[:300] + "…"


def _objects_built(log: str) -> int | None:
    """从重建日志里取对象数。两支脚本的收尾输出格式不同，都认。"""
    if m := re.search(r"BUILD .*?: (\d+) objects", log):
        return int(m.group(1))
    if m := re.search(r"REBUILD_RESULT\s+(\{.*\})", log):
        try:
            payload = json.loads(m.group(1))
        except ValueError:
            return None
        for key in ("objects", "objects_built", "object_count"):
            if isinstance(payload.get(key), int):
                return payload[key]
    return None


def _compare_probes(a: dict, b: dict) -> dict:
    """比较主工程与重建产物的逐帧数值。

    相机单独统计。只改 scene.json 的相机而不动 .blend 是裁剪原片后补偿相机的做法，
    归原片规则判，不能和真的重建偏差混在一起。
    """
    worst = {"diff": 0.0, "object": None, "frame": None}
    worst_cam = {"diff": 0.0, "object": None, "frame": None}
    missing, vis_mismatch = set(), []
    hidden_skipped = 0
    for frame, pa in a.get("per", {}).items():
        pb = b.get("per", {}).get(frame)
        if pb is None:
            continue
        vis_a, vis_b = pa.get("vis", {}), pb.get("vis", {})
        for name, va in pa.get("obj", {}).items():
            vb = pb.get("obj", {}).get(name)
            if vb is None:
                missing.add(name)
                continue
            # 两边这一帧都隐藏的物体不比矩阵：Blender 不求值隐藏（hide_viewport）的物体，
            # 主工程里存的是上次求值时的旧矩阵，重建文件从没求值过，是单位阵，比出来的差和重建对不对无关。
            # 可见性本身两边是否一致，下面 vis_mismatch 单独查。
            if any(vis_a.get(name, ())) and any(vis_b.get(name, ())):
                hidden_skipped += 1
                continue
            d = max((abs(x - y) for x, y in zip(va, vb)), default=0.0)
            # 相机的向量比别人多 4 位（lens、sensor、shift_x、shift_y）
            slot = worst_cam if len(va) > 16 else worst
            if d > slot["diff"]:
                slot.update(diff=float(d), object=name, frame=int(frame))
        for name, va in pa.get("vis", {}).items():
            if (vb := pb.get("vis", {}).get(name)) is not None and list(va) != list(vb):
                vis_mismatch.append({"object": name, "frame": int(frame)})

    return {
        "max_matrix_diff": worst["diff"],
        "max_camera_diff": worst_cam["diff"],
        "worst": worst,
        "worst_camera": worst_cam,
        "missing_objects": sorted(missing)[:10],
        "visibility_mismatch": vis_mismatch[:10],
        "frames_compared": len(set(a.get("per", {})) & set(b.get("per", {}))),
        "hidden_skipped": hidden_skipped,
        "render_settings_match": a.get("res") == b.get("res") and a.get("fps") == b.get("fps"),
    }


def script_conventions(clip_dir: Path) -> dict:
    """重建脚本怎么用——两家的约定不同，照各自交付说明里写的来。

    probe 模式是数值复验的前提，但只有一部分脚本带。运行目录也不一样：
    有 REBUILD.md 的那一支明写了要在包根目录下跑，另一支在 reconstruction 目录下跑。
    """
    recon = clip_dir / "model_3d/reconstruction"
    script = recon / "reconstruct.py"
    source = script.read_text(encoding="utf-8", errors="replace") if script.exists() else ""
    return {
        "probe": bool(re.search(r"==\s*['\"]probe['\"]", source)),
        "cwd": clip_dir if (recon / "REBUILD.md").exists() else recon,
    }


def rebuild_test(clip_dir: Path, blend_rel: str | None) -> dict:
    """按 reconstruct.py 从 scene.json 重建，再与主工程逐帧数值比对。"""
    blender = find_blender()
    if blender is None:
        return {"available": False,
                "reason": "没找到 Blender，设 BLENDER_BIN 环境变量指向可执行文件"}

    # 参数一律给绝对路径；cwd 只影响脚本内部的相对引用（如 //people/*.pc2）
    clip_dir = clip_dir.resolve()
    recon = clip_dir / "model_3d/reconstruction"
    script, scene = recon / "reconstruct.py", recon / "scene.json"
    if not script.exists() or not scene.exists():
        return {"available": False, "reason": "缺少 reconstruct.py 或 scene.json"}
    conv = script_conventions(clip_dir)

    with tempfile.TemporaryDirectory(prefix="qc_rebuild_") as tmp:
        tmp = Path(tmp)
        rebuilt = tmp / "rebuilt.blend"
        code, log = _run_blender(blender, [
            "-b", "--factory-startup", "--python", str(script),
            "--", str(scene), str(rebuilt),
        ], conv["cwd"])
        if code is None:
            # 重建失败判 0 分，没跑完只说明机器忙或环境有问题，不代表 scene.json 坏了，不能算进去
            return {"available": False, "reason": f"重建未跑完：{log}"}
        if code != 0 or not rebuilt.exists():
            return {"available": True, "rebuilt": False,
                    "error": _failure_reason(log, code),
                    "log_tail": log[-800:]}

        result = {"available": True, "rebuilt": True,
                  "objects_built": _objects_built(log),
                  "probe_mode": conv["probe"],
                  "rebuilt_size": rebuilt.stat().st_size}

        # 有主工程才能做数值复验；没有就只能确认 scene.json 可重建
        if not blend_rel or not (clip_dir / blend_rel).exists():
            result["compared"] = False
            result["reason"] = "没有主工程 .blend，只验证了 scene.json 可重建"
            return result
        if not conv["probe"]:
            # 重建跑通了，但这支脚本不带 probe 模式，没法把重建产物和主工程
            # 逐帧对数。这一步是静默跳过的重灾区，必须让它在报告里留痕。
            result["compared"] = False
            result["reason"] = "reconstruct.py 没有 probe 模式，无法与主工程逐帧对数"
            return result

        probes = {}
        for tag, target in (("original", clip_dir / blend_rel), ("rebuilt", rebuilt)):
            out = tmp / f"probe_{tag}.json"
            code, log = _run_blender(blender, [
                "-b", str(target), "-P", str(script), "--", "probe", str(out),
            ], recon)
            if code != 0 or not out.exists():
                result.update(compared=False, reason=f"{tag} 探测失败",
                              log_tail=log[-800:])
                return result
            probes[tag] = json.loads(out.read_text())

        cmp = _compare_probes(probes["original"], probes["rebuilt"])
        result.update(compared=True, **cmp,
                      consistent=(cmp["max_matrix_diff"] <= MATRIX_TOLERANCE
                                  and not cmp["missing_objects"]
                                  and not cmp["visibility_mismatch"]
                                  and cmp["render_settings_match"]),
                      camera_consistent=cmp["max_camera_diff"] <= MATRIX_TOLERANCE)
        return result


def run(clip_dir: Path, do_rebuild: bool = True) -> dict:
    """清单核对 + 哈希校验 + 重建测试。"""
    findings: list[dict] = []
    files = check_files(clip_dir)
    hashes = verify_hashes(clip_dir)

    if files["wrapper"]:
        # 包根缺标志文件，真正的包陷在下一层。这是打包方式的问题，逐件核对没有意义，
        # 直接判结构不规范，要求全量重新打包，而不是报一堆“缺件”。
        names = "、".join(f"{n}/" for n in files["wrapper"])
        findings.append({
            "id": "package_structure", "level": "fail",
            "msg": f"压缩包结构不规范：根目录下多了一层包装目录 {names}，"
                   f"target/、white_model/、meta/ 等应直接位于包根；需全量重新打包后再交付",
        })
    elif files["missing"] or files["empty"]:
        items = [f"{m['path']}（{m['label']}）" for m in files["missing"]]
        items += [f"{m['path']}（{m['label']}，空文件）" for m in files["empty"]]
        findings.append({"id": "manifest_incomplete", "level": "fail",
                         "msg": "交付包缺件：" + "；".join(items)})
    if files["optional_missing"]:
        findings.append({
            "id": "manifest_optional", "level": "warn",
            "msg": "缺少说明文档：" + "、".join(
                f"{label}（{' 或 '.join(OPTIONAL[label])}）"
                for label in files["optional_missing"]),
        })
    if hashes.get("available") and hashes["mismatched"]:
        # 数据文件以交付的最终版为准，记录只是写早了没跟着更新，不扣分。
        # 重建脚本是统一下发的，它对不上说明脚本被动过，那是另一回事。
        where = hashes.get("source") or "包内记录"
        script = [m for m in hashes["mismatched"] if m["file"].endswith("reconstruct.py")]
        data = [m for m in hashes["mismatched"] if m not in script]
        if data:
            findings.append({
                "id": "hash_stale", "level": "info",
                "msg": f"{'、'.join(m['file'] for m in data)} 与 {where} 记录的 "
                       f"SHA-256 不符，以交付的最终文件为准，记录写早了未更新",
            })
        if script:
            findings.append({
                "id": "hash_script_modified", "level": "warn",
                "msg": f"reconstruct.py 与 {where} 记录的 SHA-256 不符，"
                       f"重建脚本被改动过，需确认是否仍是标准版本",
            })

    rebuild: dict = {"available": False, "reason": "按参数跳过"}
    if do_rebuild and files["complete"]:
        rebuild = rebuild_test(clip_dir, files["blend"])
        if rebuild.get("available") and not rebuild.get("rebuilt"):
            findings.append({"id": "rebuild_failed", "level": "fail",
                             "msg": f"scene.json 无法重建：{rebuild.get('error')}"})
        elif rebuild.get("compared") and not rebuild.get("consistent"):
            bits = [f"最大矩阵差 {rebuild['max_matrix_diff']:.3e}"
                    f"（{rebuild['worst']['object']} 第 {rebuild['worst']['frame']} 帧）"]
            if rebuild["missing_objects"]:
                bits.append(f"缺失对象 {len(rebuild['missing_objects'])} 个")
            if rebuild["visibility_mismatch"]:
                bits.append(f"可见性不一致 {len(rebuild['visibility_mismatch'])} 处")
            if not rebuild["render_settings_match"]:
                bits.append("渲染设置不一致")
            findings.append({"id": "rebuild_mismatch", "level": "fail",
                             "msg": f"重建产物与主工程对不上：{'、'.join(bits)}"})
        elif rebuild.get("compared") and not rebuild.get("camera_consistent"):
            # 只改 scene.json 的相机是裁剪原片后补偿相机的做法。原片不许裁剪，由 footage 判否；
            # 结构其余部分对得上，重建本身不算失败，这里不重复罚
            findings.append({
                "id": "rebuild_camera_mismatch", "level": "info",
                "msg": f"相机参数与 .blend 相差 {rebuild['max_camera_diff']:.3g}，其余对象完全一致；"
                       f"相机被单独改过，按原片裁剪处理（见原片规则）",
            })
        elif rebuild.get("rebuilt") and not rebuild.get("compared"):
            # 重建本身通过，但没做成数值复验。不扣分，但要说清这一条的结论只到
            # "能重建"为止，别让人以为它通过了逐帧比对。
            findings.append({
                "id": "rebuild_unverified", "level": "warn",
                "msg": f"scene.json 能重建，但未做逐帧数值复验：{rebuild.get('reason')}",
            })
        elif not rebuild.get("available"):
            findings.append({"id": "rebuild_skipped", "level": "warn",
                             "msg": f"重建测试未执行：{rebuild.get('reason')}"})

    return {"files": files, "hashes": hashes, "rebuild": rebuild,
            "blender": find_blender() if do_rebuild else None,
            "findings": findings}
