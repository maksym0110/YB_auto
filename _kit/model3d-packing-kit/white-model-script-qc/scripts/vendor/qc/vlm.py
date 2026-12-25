"""Tier 3：豆包 Seed 2.1 Pro 视觉评审。

comparison.mp4 本身就是原片在上、白模在下的逐帧对照，整段送进去比抽帧拼图信息量大。
机器指标一并作为上下文传入，让模型带着具体线索去看画面。
"""

import base64
import json
import urllib.error
import urllib.request
from pathlib import Path

from . import config

DIMENSIONS = {
    "D1": "规格与封装：源视频分辨率/帧率是否与白模一致，画面有无马赛克、台标、水印、黑边",
    "D2": "物理合理性：人物或物体是否悬浮、陷入地面、穿模，支撑关系是否成立",
    "D3": "时间连续性：是否有瞬移、突然出现或消失、抖动、脚底打滑、肢体脱节",
    "D4": "空间与透视：白模的场景结构、透视角度、物体摆放方向与前后关系是否与原片一致",
}

_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["dimensions", "issues", "summary"],
    "properties": {
        "dimensions": {
            "type": "object",
            "additionalProperties": False,
            "required": list(DIMENSIONS),
            "properties": {
                d: {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["score", "reason"],
                    "properties": {
                        "score": {"type": "integer", "minimum": 1, "maximum": 5},
                        "reason": {"type": "string"},
                    },
                } for d in DIMENSIONS
            },
        },
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["dimension", "timestamp", "severity", "description"],
                "properties": {
                    "dimension": {"type": "string", "enum": list(DIMENSIONS)},
                    "timestamp": {"type": "string"},
                    "severity": {"type": "string", "enum": ["轻微", "中等", "严重"]},
                    "description": {"type": "string"},
                },
            },
        },
        "summary": {"type": "string"},
    },
}

_INTRO = {
    "split": """你在质检一批「方块人」三维重建数据。

给你的两段视频**时间轴完全对齐、时长帧数一致**：
- 第一段是原始实拍片段。
- 第二段是按它重建的白模动画。
请按时间戳把两段的同一时刻逐一对照。
""",
    "comparison": """你在质检一批「方块人」三维重建数据。

视频是上下拼接的对照：**上半幅是原始实拍片段，下半幅是按它重建的白模动画**。
""",
}

_PROMPT = """{intro}
白模里人物由头、躯干、四肢共 10 个几何体块组成，场景只做简化结构面，不是精确模型。
配色约定：主角红色，第二角色蓝色，其他角色各一色，可交互物件橙色，背景灰色。

请按同一时刻逐帧对照原片与白模，就下面四个维度各打 1 到 5 分（5 分最好）：

{dims}

评分口径：
- 5 = 没有可见问题，可直接入库
- 4 = 有轻微瑕疵但不影响使用
- 3 = 有明确问题，需要人工确认
- 2 = 缺陷明显，应退回返修
- 1 = 严重不可用

注意事项：
- 白模是简化结构，缺少手指、表情、布料褶皱、背景群演，这些**不算缺陷**，不要因此扣分。
- 要判断的是重建与原片是否对应：动作对不对得上、位置和朝向对不对、空间前后关系对不对。
- 发现问题时请给出时间戳（形如 00:02.5）和具体描述，不要泛泛而谈。

{metrics}
请严格按给定的 JSON 结构输出。"""


def _metrics_block(summary: str) -> str:
    if not summary:
        return ""
    return ("以下是对这条数据的程序化检测结果，供你参考定位，"
            "但请以你自己看到的画面为准：\n" + summary + "\n\n")


def build_prompt(metrics_summary: str = "", mode: str = "split") -> str:
    dims = "\n".join(f"- {k}（{v}）" for k, v in DIMENSIONS.items())
    return _PROMPT.format(intro=_INTRO[mode], dims=dims,
                          metrics=_metrics_block(metrics_summary))


def _data_url(path: Path) -> str:
    return "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode()


def _inputs(clip_dir: Path, mode: str) -> list[tuple[str, Path]]:
    if mode == "comparison":
        return [("原片在上、白模在下的对照视频", clip_dir / config.P_COMPARISON)]
    return [("第一段：原始实拍", clip_dir / config.P_SOURCE),
            ("第二段：白模重建", clip_dir / config.P_WHITE)]


def run(clip_dir: Path, metrics_summary: str = "", api_key: str | None = None,
        mode: str | None = None) -> dict:
    """把画面送给豆包评审。

    默认把原片和白模拆成两段分别传，各自独享单帧像素预算；
    拼接成一条会让两边都被压到一半分辨率，细节判断吃亏。
    """
    mode = mode or config.VLM_INPUT_MODE
    videos = _inputs(clip_dir, mode)

    missing = [p.name for _, p in videos if not p.exists()]
    if missing:
        return {"available": False, "error": f"缺少 {'、'.join(missing)}"}

    sizes = {p.name: p.stat().st_size / 1048576 for _, p in videos}
    for name, mb in sizes.items():
        if mb > config.VLM_MAX_VIDEO_MB:
            return {"available": False,
                    "error": f"{name} 有 {mb:.1f}MB，超过 base64 单视频 "
                             f"{config.VLM_MAX_VIDEO_MB}MB 上限，需改走 Files API"}
    encoded_mb = sum(sizes.values()) * 4 / 3
    if encoded_mb > config.VLM_MAX_REQUEST_MB:
        return {"available": False,
                "error": f"base64 后约 {encoded_mb:.1f}MB，超过请求体 "
                         f"{config.VLM_MAX_REQUEST_MB}MB 上限，需改走 Files API"}

    key = api_key or config.ark_api_key()
    if not key:
        return {"available": False, "error": "没有 ARK_API_KEY"}

    content: list[dict] = []
    for label, path in videos:
        content.append({"type": "text", "text": f"【{label}】"})
        content.append({"type": "video_url",
                        "video_url": {"url": _data_url(path), "fps": config.VLM_FPS}})
    content.append({"type": "text", "text": build_prompt(metrics_summary, mode)})

    payload = {
        "model": config.ARK_MODEL,
        "thinking": {"type": "enabled"},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "qc_review", "strict": True, "schema": _SCHEMA},
        },
        "messages": [{"role": "user", "content": content}],
    }

    request = urllib.request.Request(
        config.ARK_BASE_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=config.VLM_TIMEOUT_S) as resp:
            body = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return {"available": False,
                "error": f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:400]}"}
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        return {"available": False, "error": f"请求失败: {exc}"}

    try:
        content = body["choices"][0]["message"]["content"]
        review = json.loads(content)
    except (KeyError, IndexError, ValueError) as exc:
        return {"available": False, "error": f"返回内容无法解析: {exc}",
                "raw": str(body)[:1000]}

    return {
        "available": True,
        "model": body.get("model", config.ARK_MODEL),
        "usage": body.get("usage"),
        "input_mode": mode,
        "videos": {name: round(mb, 2) for name, mb in sizes.items()},
        "fps": config.VLM_FPS,
        **review,
    }
