"""原片规范：交付的原片只许去黑边和重新编码，不许裁剪、拉伸或放大。

下发的源片已经找不到，没法逐帧比对，只能看交付包自己留下的线索。这些线索前面几层都已算好：

- 裁剪：meta.json 声明了 logo_crop / crop，等于自己承认裁过；场景相机 shift 非零，裁窗不居中时
  才要这样补偿；重建测试里 .blend 与 scene.json 的相机对不上，只改 scene.json 的相机正是
  裁剪原片后补偿相机的做法。
- 拉伸：容器的像素宽高比（SAR）偏离 1:1。
- 放大：像素取证可信地判出放大，且扣掉放大倍数后有效画面不足 1080P。只是「疑似放大、证据不稳」的
  仍只作提示：实测可信的命中里有满 1080P 的（1.13 倍、有效宽 1916），不能据此判否。

居中裁剪后放大回原尺寸、相机又没留下 shift 且像素取证不可信的，以及直接烧进像素、SAR 仍是 1:1 的
拉伸，这里看不出来，要靠 agent 和人工抽检。
"""

from pathlib import Path

from . import config

CROP_KEYS = ("logo_crop", "crop")
SHIFT_EPS = 1e-9

# 线索类别 → (finding id, 消息里的说法)
KINDS = {
    "cropped": ("footage_cropped", "裁剪"),
    "stretched": ("footage_stretched", "拉伸"),
    "upscaled": ("footage_upscaled", "放大"),
}


def run(clip_dir: Path, probe_r: dict, effres_r: dict, manifest_r: dict | None) -> dict:
    meta = probe_r.get("meta") or {}
    clues: dict[str, list[str]] = {k: [] for k in KINDS}

    if declared := [k for k in CROP_KEYS if meta.get(k)]:
        clues["cropped"].append(f"meta.json 声明了 {'、'.join(declared)}")
    shifts = {n: s for n, s in (effres_r.get("camera_shifts") or {}).items()
              if abs(s[0]) > SHIFT_EPS or abs(s[1]) > SHIFT_EPS}
    if shifts:
        cams = "、".join(f"{n}（{s[0]:+.4f}, {s[1]:+.4f}）" for n, s in shifts.items())
        clues["cropped"].append(f"场景相机 shift 非零：{cams}，裁窗不居中时才要这样补偿")
    rebuild = (manifest_r or {}).get("rebuild") or {}
    if rebuild.get("compared") and not rebuild.get("camera_consistent"):
        clues["cropped"].append(f"scene.json 的相机与 .blend 相差 {rebuild['max_camera_diff']:.3g}，"
                                f"只改 scene.json 的相机是裁剪原片后补偿相机的做法")

    src = (probe_r.get("videos") or {}).get("source") or {}
    if (sar := src.get("sar_value")) and abs(sar - 1.0) > config.SAR_TOL:
        clues["stretched"].append(f"原片像素宽高比 {src.get('sar')}，不是方形像素，"
                                  f"播放时画面横向{'拉宽' if sar > 1 else '压窄'} {abs(sar - 1):.1%}")

    pixels = effres_r.get("pixel_estimate") or {}
    if pixels.get("trusted") and effres_r.get("pass") is False:
        clues["upscaled"].append(f"像素取证判定原片被放大 {pixels['scale']:.2f} 倍，有效画面只有 "
                                 f"{effres_r['effective_width']}x{effres_r['effective_height']}，不足 1080P")

    findings = [{"id": fid, "level": "fail", "msg": f"原片不允许{what}：{'；'.join(clues[k])}"}
                for k, (fid, what) in KINDS.items() if clues[k]]
    return {"clues": clues, "findings": findings}
