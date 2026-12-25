"""全局常量与密钥来源。"""

import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
# 独立批次用 QC_OUT_DIR 把库、单条 JSON 和 summary.csv 整体挪走，
# 否则几千条结果会混进上一批的 out/ 里、并覆盖它的 summary.csv。
OUT_DIR = Path(os.environ.get("QC_OUT_DIR") or REPO_ROOT / "out")
JSON_DIR = OUT_DIR / "json"      # 每条 clip 的 .qc.json 单独放这里，不平铺在 out 下
DB_PATH = OUT_DIR / "qc.sqlite3"

# 检查项或阈值有实质变动时递增，用于区分不同规则版本下跑出的结论
QC_VERSION = "0.9.7"

# ---------------------------------------------------------------- 豆包 / 方舟
ARK_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
ARK_MODEL = "doubao-seed-2-1-pro-260915"
VLM_FPS = 4.0                 # 取值范围 [0.2, 5]
VLM_TIMEOUT_S = 900           # 开深度思考后单条可能跑几分钟
VLM_MAX_VIDEO_MB = 50         # base64 单个视频的硬上限
VLM_MAX_REQUEST_MB = 64       # 整个请求体的硬上限

# 送给模型的画面形式：
#   "split"      原片和白模两段分别送，各自独享单帧 67 万像素的预算
#   "comparison" 送上下拼接的对照视频，token 省一半但每一半只剩一半分辨率
# 方舟单帧像素上限是 max_frame_tokens * 42 * 42，钳制在 [110000, 670000]，
# 拼接视频会让原片和白模各自被压到约 800x420，细节判断吃亏。
VLM_INPUT_MODE = "split"

# ---------------------------------------------------------------- 验收标准
# 1080P 按原始画幅算，不强制 16:9：有效画面等比放进 1920x1080 的框里，至少撑满一个方向。
# 宽于 16:9 的（2.39:1）由宽度定，窄于 16:9 的（4:3 的 1440x1080）由高度定。
TARGET_WIDTH = 1920
TARGET_HEIGHT = 1080
# 撑满比例的容差，吸收 1916x1080、1920x1072 这类编码对齐。全批实测撑满比例在
# 0.9926 与 0.9594 之间完全断档，1% 落在空隙里；再宽就会放过 1842x1036 这种真短 4% 的
RES_FILL_TOL = 0.01
# 原片只许去黑边和重新编码，不许裁剪、拉伸、放大。像素宽高比偏离 1:1 超过这个比例算拉伸；
# 容差吸收 959:960 这类编码取整（实测 bingzi 有 1 条）
SAR_TOL = 0.01

# ---------------------------------------------------------------- 甲方验收：交付声明
# 甲方要求每个包有效的演员关联，并写明场景帧和画面如何对应到原片（帧率、裁切、补黑边）。
# 键名以甲方交付规格为准，这里先列出能想到的写法，拿到规格后按需增删。
ACTOR_LINK_KEYS = ("actor_links", "actors", "people", "persons")
ACTOR_SCENE_KEYS = ("scene_object", "object", "rig", "root", "armature", "scene")
ACTOR_FOOTAGE_KEYS = ("footage_person", "person_id", "track_id", "footage_id", "track", "person", "label")
FPS_KEYS = ("fps", "frame_rate", "source_fps")
FRAME_MAP_KEYS = ("source_frames_0based", "source_frame_range", "frame_mapping", "frame_offset",
                  "source_frame_start")
PICTURE_MAP_KEYS = ("logo_crop", "crop", "letterbox", "padding", "picture_mapping")
# 原片自带黑边时要写明补边；裁切类的键不算（原片不许裁剪，另由原片规则判）
PADDING_KEYS = ("letterbox", "padding", "picture_mapping")
# 演员关联与映射声明是否按否决项算。现有供应商普遍没写，规则一上线会整批不通过，过渡期可先改 False 只告警
PACKAGE_DECLARATIONS_ENFORCED = True

# ---------------------------------------------------------------- clip 内相对路径
P_SOURCE = "target/original.mp4"
P_WHITE = "white_model/blendervid.mp4"
P_COMPARISON = "comparison/comparison.mp4"
P_META = "meta/meta.json"


def scene_json_path(clip_dir: Path) -> Path:
    """scene.json 的文件名含 clip id，用 meta.json 的声明定位，失败则回退到通配。"""
    import json

    meta = clip_dir / P_META
    if meta.exists():
        try:
            declared = json.loads(meta.read_text(encoding="utf-8")).get("scene_json_path")
            if declared and (clip_dir / declared).exists():
                return clip_dir / declared
        except (ValueError, OSError):
            pass
    hits = sorted(clip_dir.glob("model_3d/reconstruction/scene.json"))
    return hits[0] if hits else clip_dir / "model_3d/reconstruction/scene.json"


def ark_api_key() -> str | None:
    """优先环境变量；回退到仓库根目录的 doubao 文件（明文密钥，已在 .gitignore 里）。"""
    key = os.environ.get("ARK_API_KEY")
    if key:
        return key.strip()
    f = REPO_ROOT / "doubao"
    if f.exists():
        m = re.search(r"(?:key|api[_-]?key)\s*[:：]\s*(\S+)", f.read_text(encoding="utf-8"), re.I)
        if m:
            return m.group(1).strip()
    return None
