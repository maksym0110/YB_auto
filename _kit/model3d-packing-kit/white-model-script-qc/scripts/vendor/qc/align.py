"""对齐：每个人经交付相机渲染（场景自己的物体挡在前面），与原片里的人比 IoU，每 10 帧算一帧，逐人平均至少 0.5。

分三步，前两步的结果缓存在 QC_OUT_DIR/masks/ 下，质检时只读缓存：
1. render：开 Blender 用交付相机给每个角色渲遮罩（blender_masks.py）。主环境跑；
2. segment：原片同样的帧做人物实例分割（torchvision 的 Mask R-CNN v2，COCO 的 person 类）。GPU 环境跑；
3. 质检（run）：逐帧把渲染出的角色和画面里的人按 IoU 从高到低配对，逐个角色取平均。

有带锚点的演员关联（meta.json 的 actor_links）时按关联认人，与甲方一致：在锚点帧找到那个人，
往前往后逐个取样帧跟下去，逐帧和角色渲染比。没有关联或没有锚点时只能逐帧配对：每帧给每个角色
找重合最大、还没被别人占的那个人。
角色在渲染里露出的面积太小（出画、几乎全被挡住）的帧不算，那几帧画面上本就没法比。

用法：
    python3 -m qc.align render <批次目录> [--jobs 16]
    .venv-gpu/bin/python -m qc.align segment <批次目录> [--device cuda:0] [--shard 0/2]
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import config

STEP = 10                     # 每 10 帧取一帧
WIDTH = 640                   # 遮罩渲染宽度，原片分割结果缩到同样大小再比
IOU_MIN = 0.5
MIN_AREA_FRAC = 0.002         # 角色在渲染里露出的面积不到画面的这个比例，这一帧不算
DET_SCORE = 0.5               # 画面人物检测的置信度下限
MASK_THRESHOLD = 0.5
MIN_SCORED_FRAMES = 3         # 匹配上画面人物的帧太少，就不下对齐结论
MIN_SCORED_FRAC = 0.5         # 可见帧里至少这么大比例匹配上了，才据此判不合格
RENDER_TIMEOUT_S = 900
OCCLUDER = 255
TRACK_IOU_MIN = 0.2           # 按演员关联跟人：相邻两个取样帧的掩码重合至少这么多才算同一个人
TRACK_MAX_GAP = 2             # 最多连续跟丢这么多个取样帧（暗光漏检、被挡），再丢就停
# 次优的人与预测的重合达到最优的这个比例，就算分不清（两人交错、互相遮挡），这个方向不再往下跟：
# 取样帧隔 10 帧又没有外观信息，硬选会跟到别人身上，之后一路都错
TRACK_AMBIGUOUS = 0.5
LINK_WORSE_BY = 0.2           # 逐帧找重合最大的人比按关联配对的平均 IoU 高出这么多，提示关联可能指错了人


def mask_dir() -> Path:
    return config.OUT_DIR / "masks"


def _paths(clip_id: str) -> tuple[Path, Path]:
    d = mask_dir()
    return d / f"{clip_id}.render.npz", d / f"{clip_id}.footage.npz"


def sample_frames(frame_start: int, frame_end: int) -> list[int]:
    return list(range(frame_start, frame_end + 1, STEP))


def _clips(root: Path) -> list[Path]:
    """root 本身是 clip，或其下 data/ 里、或各子批次的 data/ 里的 clip（有 meta.json 和原片的目录）。"""
    if (root / config.P_META).exists():
        return [root]
    dirs = [root / "data"] if (root / "data").is_dir() else \
        sorted(d / "data" for d in root.iterdir() if (d / "data").is_dir()) or [root]
    return [c for d in dirs for c in sorted(d.iterdir())
            if (c / config.P_META).exists() and (c / config.P_SOURCE).exists()]


# ---------- 1. 渲染遮罩 ----------

def render_clip(clip_dir: Path) -> str:
    from . import geom, manifest

    out, _ = _paths(clip_dir.name)
    if out.exists():
        return "已有"
    blender = manifest.find_blender()
    blends = sorted(clip_dir.glob("model_3d/*.blend"))
    if blender is None or not blends:
        return "缺 Blender 或主工程"
    scene = geom.Scene(config.scene_json_path(clip_dir))
    chars = scene.characters()
    if not chars:
        return "没有角色"
    spec = {"frames": sample_frames(scene.frame_start, scene.frame_end), "width": WIDTH,
            "characters": {r: {"rig": i.get("rig"),
                               "meshes": sorted(set((i.get("parts") or {}).values()) | set(i.get("meshes") or [])
                                                | geom._character_meshes(scene, r, i.get("rig")))}
                           for r, i in chars.items()}}
    env = dict(os.environ)
    gl = config.REPO_ROOT / ".gl/usr/lib/x86_64-linux-gnu"   # 无头 EGL 的加载器，见 README
    if gl.exists():
        env["LD_LIBRARY_PATH"] = f"{gl}:{env.get('LD_LIBRARY_PATH', '')}"
    out.parent.mkdir(parents=True, exist_ok=True)
    # tmp 放在输出目录旁边，os.replace 不能跨文件系统（/tmp 常是另一块盘）
    with tempfile.TemporaryDirectory(prefix="qc_align_", dir=out.parent) as tmp:
        spec_path, part = Path(tmp) / "spec.json", Path(tmp) / "masks.npz"
        spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
        cmd = [str(blender), "-b", str(blends[0]), "-P",
               str(Path(__file__).with_name("blender_masks.py")), "--", str(spec_path), str(part)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=RENDER_TIMEOUT_S, env=env)
        except subprocess.TimeoutExpired:
            return "渲染超时"
        if "QC_MASKS_OK" not in proc.stdout or not part.exists():
            tail = (proc.stderr or proc.stdout)[-300:].replace("\n", " ")
            return f"渲染失败：{tail}"
        os.replace(part, out)
    return "完成"


def _render_all(root: Path, jobs: int) -> int:
    clips = _clips(root)
    todo = [c for c in clips if not _paths(c.name)[0].exists()]
    print(f"{len(clips)} 条，待渲染 {len(todo)} 条 -> {mask_dir()}", flush=True)
    bad = 0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futs = {pool.submit(render_clip, c): c for c in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            c = futs[fut]
            try:
                status = fut.result()
            except Exception as exc:  # noqa: BLE001
                status = f"异常：{exc}"
            if status not in ("完成", "已有"):
                bad += 1
                print(f"  [{c.name}] {status}", flush=True)
            if i % 50 == 0 or i == len(todo):
                print(f"  …{i}/{len(todo)}", flush=True)
    return 1 if bad else 0


# ---------- 2. 原片人物分割（GPU 环境） ----------

def _decode(video: Path, indices: list[int]) -> tuple[np.ndarray, int, int]:
    """按原分辨率解出原片的这些帧 (K,H,W,3)。"""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "json", str(video)],
                           capture_output=True, text=True, check=True)
    s = json.loads(probe.stdout)["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    expr = "+".join(f"eq(n\\,{i})" for i in indices)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select='{expr}'",
                          "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3), w, h


def _segment_all(root: Path, device: str, shard: str | None, batch: int) -> int:
    import torch
    import torch.nn.functional as F
    from torchvision.models.detection import (MaskRCNN_ResNet50_FPN_V2_Weights,
                                              maskrcnn_resnet50_fpn_v2)

    clips = _clips(root)
    if shard:
        k, n = (int(x) for x in shard.split("/"))
        clips = clips[k::n]
    todo = [c for c in clips if _paths(c.name)[0].exists() and not _paths(c.name)[1].exists()]
    print(f"{len(clips)} 条，待分割 {len(todo)} 条（{device}）", flush=True)
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model = maskrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=DET_SCORE).eval().to(device)
    person = weights.meta["categories"].index("person")
    bad = 0
    for n_done, clip in enumerate(todo, 1):
        render_path, out = _paths(clip.name)
        try:
            r = np.load(render_path)
            frames, (mh, mw) = r["frames"], r["masks"].shape[1:]
            meta = json.loads((clip / config.P_META).read_text(encoding="utf-8"))
            start = int(meta.get("frame_start") or frames.min())
            idx = [int(f) - start for f in frames]
            imgs, _, _ = _decode(clip / config.P_SOURCE, idx)
            det_frame, det_score, det_masks = [], [], []
            with torch.inference_mode():
                for s in range(0, len(imgs), batch):
                    x = [torch.from_numpy(im).to(device).permute(2, 0, 1).float() / 255.0 for im in imgs[s:s + batch]]
                    for j, o in enumerate(model(x)):
                        keep = (o["labels"] == person) & (o["scores"] >= DET_SCORE)
                        if not keep.any():
                            continue
                        m = F.interpolate(o["masks"][keep], size=(mh, mw), mode="bilinear", align_corners=False)
                        m = (m[:, 0] > MASK_THRESHOLD).cpu().numpy()
                        det_frame += [int(frames[s + j])] * len(m)
                        det_score += o["scores"][keep].cpu().tolist()
                        det_masks.append(np.packbits(m.reshape(len(m), -1), axis=1))
            np.savez_compressed(out, frames=frames[:len(imgs)], shape=np.array([mh, mw]),
                                det_frame=np.array(det_frame, np.int32), det_score=np.array(det_score, np.float32),
                                det_masks=np.concatenate(det_masks) if det_masks
                                else np.zeros((0, (mh * mw + 7) // 8), np.uint8))
        except Exception as exc:  # noqa: BLE001
            bad += 1
            print(f"  [{clip.name}] 分割失败：{exc}", flush=True)
        if n_done % 50 == 0 or n_done == len(todo):
            print(f"  …{n_done}/{len(todo)}", flush=True)
    return 1 if bad else 0


# ---------- 3. 质检 ----------

def _match(ious: np.ndarray) -> list[tuple[int, int]]:
    """按 IoU 从高到低贪心配对，一个人只配一个角色。"""
    pairs, used_r, used_c = [], set(), set()
    for flat in np.argsort(-ious, axis=None):
        i, j = np.unravel_index(flat, ious.shape)
        if ious[i, j] <= 0:
            break
        if i in used_r or j in used_c:
            continue
        pairs.append((int(i), int(j)))
        used_r.add(i)
        used_c.add(j)
    return pairs


def _picture(h: int, w: int, footage_res: tuple | None,
             pixel_r: dict | None) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """渲染在原片画框里占的那块 (y0, y1, x0, x1)，以及原片里真正有画面的区域，都换到缓存遮罩的坐标下。

    缓存里的原片分割是把整幅原片缩到渲染尺寸存的：两者宽高比不同时原片被压扁了，渲染得按同样的比例
    等比放进画框、居中补边（与交付的 display-contain 一致）才能比。原片自带的黑边里什么都看不到，
    渲染伸进黑边的部分不能算没对上，所以比较只在扣掉对称黑边后的有效画面里做。
    """
    y0, y1, x0, x1 = 0, h, 0, w
    if footage_res and all(footage_res):
        fa, ra = footage_res[0] / footage_res[1], w / h
        if ra > fa * 1.01:                          # 渲染更宽：上下补边
            y0 = (h - round(h * fa / ra)) // 2
            y1 = h - y0
        elif ra < fa / 1.01:                        # 渲染更窄：左右补边
            x0 = (w - round(w * ra / fa)) // 2
            x1 = w - x0
    keep = np.zeros((h, w), bool)
    keep[y0:y1, x0:x1] = True
    lb = (pixel_r or {}).get("letterbox") or {}
    aw, ah = (pixel_r or {}).get("analysis_width"), (pixel_r or {}).get("analysis_height")
    if lb.get("detected") and aw and ah:
        ty = round(min(lb["top"], lb["bottom"]) * h / ah)
        tx = round(min(lb["left"], lb["right"]) * w / aw)
        keep[:ty] = keep[h - ty:] = False
        keep[:, :tx] = keep[:, w - tx:] = False
    return (y0, y1, x0, x1), keep


def _place(ids: np.ndarray, box: tuple[int, int, int, int], h: int, w: int) -> np.ndarray:
    """把渲染遮罩按最近邻缩放进画框里的 box，框外为背景。"""
    y0, y1, x0, x1 = box
    if (y0, y1, x0, x1) == (0, h, 0, w):
        return ids
    rows = ((np.arange(y1 - y0) + 0.5) * ids.shape[0] / (y1 - y0)).astype(int)
    cols = ((np.arange(x1 - x0) + 0.5) * ids.shape[1] / (x1 - x0)).astype(int)
    out = np.zeros((h, w), ids.dtype)
    out[y0:y1, x0:x1] = ids[np.ix_(rows, cols)]
    return out


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.logical_and(a, b).sum() / max(np.logical_or(a, b).sum(), 1))


def _box(m: np.ndarray) -> tuple[float, float, float, float]:
    """掩码的外接框，按画面宽高归一化成 (x0, y0, x1, y1)，与 actor_links 锚点同一口径。"""
    ys, xs = np.nonzero(m)
    h, w = m.shape
    return xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h


def _box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / union if union > 0 else 0.0


def _owners(clip_dir: Path) -> dict[str, str]:
    """场景对象名 → 所属角色根。按网格名前缀归组的角色没有根对象，部件网格也归到它名下。"""
    from . import geom, package

    try:
        scene = geom.Scene(config.scene_json_path(clip_dir))
    except (ValueError, KeyError, OSError):
        return {}
    chars = scene.characters()
    owner = package._owners(scene, chars)
    for root, info in chars.items():
        for name in [*(info.get("parts") or {}).values(), *(info.get("meshes") or [])]:
            owner.setdefault(name, root)
    return owner


def _declared_links(clip_dir: Path, roots: list[str]) -> dict[str, dict]:
    """meta.json 里带锚点的演员关联：{角色根: {"frame": 场景帧, "box": 归一化外接框}}。

    关联对象写成角色根、骨架或其子对象都认。简写 {对象: 人物} 没有锚点，定位不到画面里是哪个人，不用。
    """
    try:
        meta = json.loads((clip_dir / config.P_META).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    raw = next((meta[k] for k in config.ACTOR_LINK_KEYS if meta.get(k)), None) if isinstance(meta, dict) else None
    if not isinstance(raw, list):
        return {}
    owner: dict[str, str] | None = None
    out: dict[str, dict] = {}
    for e in raw:
        if not isinstance(e, dict):
            continue
        obj = next((str(e[k]) for k in config.ACTOR_SCENE_KEYS if e.get(k)), None)
        anchor = e.get("anchor") or {}
        box = anchor.get("bbox_norm_xyxy")
        if not obj or anchor.get("frame") is None or not (isinstance(box, (list, tuple)) and len(box) == 4):
            continue
        if obj not in roots and owner is None:
            owner = _owners(clip_dir)
        root = obj if obj in roots else (owner or {}).get(obj)
        if root in roots and root not in out:
            out[root] = {"frame": int(anchor["frame"]), "box": tuple(float(v) for v in box)}
    return out


def _shift(m: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """掩码整体平移 (dy, dx) 像素，移出去的丢掉，空出来的补 0。"""
    h, w = m.shape
    out = np.zeros_like(m)
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        m[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def _track(people: dict[int, np.ndarray], anchor: dict,
           render: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """按锚点找出画面里那个人并跟下去：{取样帧: 这个人的掩码}。

    锚点帧（或离它最近、有人检出的取样帧）上选外接框与锚点框重合最大的人，再往后、往前逐个取样帧接着找。
    取样帧隔 10 帧，人走得快、旁边又有别人时，只比上一帧掩码会跟到别人身上，所以先按角色渲染在这两帧间的
    位移把上一帧的人挪过去当预测，再找与预测重合最大的人。渲染只提供往哪儿动，不决定对没对齐：
    角色整体放偏了，位移照样对，IoU 照样低。两人交错分不清时就此停下（见 TRACK_AMBIGUOUS）。
    锚点框一个人都碰不到、或碰到的人分不清，就返回空，交给逐帧贪心。
    """
    def pick(scores: list[float]) -> int | None:
        order = np.argsort(scores)[::-1]
        best = scores[order[0]]
        second = scores[order[1]] if len(order) > 1 else 0.0
        return int(order[0]) if best > 0 and second < TRACK_AMBIGUOUS * best else None

    frames = sorted(f for f, ps in people.items() if len(ps))
    if not frames:
        return {}
    f0 = min(frames, key=lambda f: abs(f - anchor["frame"]))
    if (j := pick([_box_iou(_box(p), anchor["box"]) for p in people[f0]])) is None:
        return {}
    centroid = {f: np.argwhere(m).mean(axis=0) for f, m in render.items()}
    track = {f0: people[f0][j]}
    i0 = frames.index(f0)
    for order in (frames[i0 + 1:], frames[:i0][::-1]):
        prev, gap = f0, 0
        for f in order:
            dy, dx = ((centroid[f] - centroid[prev]).round().astype(int)
                      if f in centroid and prev in centroid else (0, 0))
            guess = _shift(track[prev], int(dy), int(dx))
            scores = [_mask_iou(p, guess) for p in people[f]]
            if max(scores) < TRACK_IOU_MIN:
                gap += 1
                if gap > TRACK_MAX_GAP:
                    break
                continue
            if (j := pick(scores)) is None:
                break
            track[f] = people[f][j]
            prev, gap = f, 0
    return track


def run(clip_dir: Path, footage_res: tuple | None = None, pixel_r: dict | None = None) -> dict:
    render_path, footage_path = _paths(clip_dir.name)
    if not (render_path.exists() and footage_path.exists()):
        missing = "渲染遮罩" if not render_path.exists() else "原片分割"
        return {"available": False, "findings": [{
            "id": "alignment_unverified", "level": "warn",
            "msg": f"对齐 IoU 没有算：缺{missing}缓存（{mask_dir()}），需先跑 qc.align render / segment"}]}
    r, f = np.load(render_path), np.load(footage_path)
    roots = [str(x) for x in r["roots"]]
    rmasks, rframes = r["masks"], [int(x) for x in r["frames"]]
    h, w = (int(x) for x in f["shape"])
    det = np.unpackbits(f["det_masks"], axis=1, count=h * w).reshape(-1, h, w).astype(bool) \
        if len(f["det_masks"]) else np.zeros((0, h, w), bool)
    det_frame = f["det_frame"]
    footage_frames = {int(x) for x in f["frames"]}
    min_px = MIN_AREA_FRAC * h * w
    box, keep = _picture(h, w, footage_res, pixel_r)
    # 每个角色记：可见帧里，逐帧贪心匹配上画面人物的 (帧, IoU)；逐帧的角色与人物掩码留给按关联配对再用
    matched: dict[str, list[tuple[int, float]]] = {root: [] for root in roots}
    visible: dict[str, int] = {root: 0 for root in roots}
    frame_chars: dict[int, dict[int, np.ndarray]] = {}
    frame_people: dict[int, np.ndarray] = {}
    for t, frame in enumerate(rframes):
        if frame not in footage_frames:
            continue
        ids = _place(rmasks[t], box, h, w)
        chars = [(k, (ids == k) & keep) for k in range(1, len(roots) + 1)]
        chars = [(k, m) for k, m in chars if m.sum() >= min_px]
        for k, _ in chars:
            visible[roots[k - 1]] += 1
        people = det[det_frame == frame] & keep
        people = people[people.any(axis=(1, 2))]
        frame_chars[frame], frame_people[frame] = dict(chars), people
        if not chars or not len(people):
            continue
        ious = np.array([[_mask_iou(m, p) for p in people] for _, m in chars])
        got = dict(_match(ious))
        for a, (k, _) in enumerate(chars):
            if a in got and ious[a, got[a]] > 0:       # 检测器在这帧附近找到了与它重叠的人
                matched[roots[k - 1]].append((frame, float(ious[a, got[a]])))

    # 带锚点的演员关联按关联认人：跟住那个人逐帧和角色渲染比，人还在、却和渲染一点不重合的帧记 0。
    # 跟不到的帧（交错分不清、跟丢）退回逐帧贪心的结果
    linked: dict[str, list[tuple[int, float]]] = {}
    linked_frames: dict[str, int] = {}
    for root, anchor in _declared_links(clip_dir, roots).items():
        k = roots.index(root) + 1
        render = {fr: cs[k] for fr, cs in frame_chars.items() if k in cs}
        if track := _track(frame_people, anchor, render):
            greedy = dict(matched[root])
            linked[root] = [(fr, _mask_iou(m, track[fr]) if fr in track else greedy[fr])
                            for fr, m in sorted(render.items()) if fr in track or fr in greedy]
            linked_frames[root] = sum(1 for fr in render if fr in track)

    result = {"available": True, "step": STEP, "characters": {},
              "picture": {"render_box": list(box), "kept_frac": round(float(keep.mean()), 3)}}
    findings = []
    for root in roots:
        greedy, vis = matched[root], visible[root]
        xs = linked.get(root, greedy)
        pairing = "actor_links" if root in linked else "greedy"
        if not xs:
            result["characters"][root] = {"visible_frames": vis, "scored_frames": 0, "pairing": pairing}
            continue
        mean = float(np.mean([v for _, v in xs]))
        worst = sorted(xs, key=lambda x: x[1])[:3]
        enough = len(xs) >= MIN_SCORED_FRAMES and (not vis or len(xs) / vis >= MIN_SCORED_FRAC)
        entry = {"visible_frames": vis, "scored_frames": len(xs), "pairing": pairing,
                 "mean_iou": round(mean, 3), "conclusive": enough,
                 "worst": [{"frame": fr, "iou": round(v, 3)} for fr, v in worst]}
        if root in linked:
            entry["linked_frames"] = linked_frames[root]
            if greedy:
                entry["greedy_mean_iou"] = round(float(np.mean([v for _, v in greedy])), 3)
        result["characters"][root] = entry
        # 匹配上的帧里平均 IoU 不足，且匹配帧够多（不是检测器零星漏检），才判不合格
        if mean < IOU_MIN and enough:
            hint = ""
            if entry.get("greedy_mean_iou", 0.0) >= mean + LINK_WORSE_BY:
                hint = f"；逐帧找重合最大的人平均能到 {entry['greedy_mean_iou']:.2f}，演员关联可能指错了人"
            findings.append({
                "id": "alignment_iou", "level": "fail",
                "msg": f"{root} 经交付相机渲染（布景遮挡在前）与画面人物的平均 IoU 只有 {mean:.3f}，"
                       f"低于 {IOU_MIN}（每 {STEP} 帧取一帧，{'按演员关联' if root in linked else ''}"
                       f"匹配上 {len(xs)}/{vis} 帧；最差第 {'、'.join(str(fr) for fr, _ in worst)} 帧："
                       f"{'、'.join(f'{v:.2f}' for _, v in worst)}）{hint}"})
    scored = [v for v in result["characters"].values() if v.get("scored_frames")]
    if not scored:
        findings.append({"id": "alignment_unverified", "level": "info",
                         "msg": "取样帧里没能把任何角色对上画面人物（多为暗光漏检或被遮挡），对齐 IoU 无从计算"})
    elif any(v.get("scored_frames") and not v.get("conclusive") for v in result["characters"].values()):
        few = [root for root, v in result["characters"].items()
               if v.get("scored_frames") and not v.get("conclusive")]
        findings.append({"id": "alignment_unverified", "level": "warn",
                         "msg": f"{'、'.join(few)} 能匹配上画面人物的取样帧太少（多为暗光漏检或被遮挡），对齐 IoU 结论不可靠"})
    result["findings"] = findings
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qc.align", description="对齐 IoU 的遮罩渲染与原片分割")
    ap.add_argument("command", choices=["render", "segment"])
    ap.add_argument("path", type=Path)
    ap.add_argument("--jobs", type=int, default=16, help="render 的并发 Blender 数")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", help="segment 分片，如 0/2 表示两块卡里的第一块")
    ap.add_argument("--batch", type=int, default=4, help="segment 每批送进模型的帧数")
    args = ap.parse_args(argv)
    root = args.path.resolve()
    if args.command == "render":
        return _render_all(root, args.jobs)
    return _segment_all(root, args.device, args.shard, args.batch)


if __name__ == "__main__":
    sys.exit(main())
