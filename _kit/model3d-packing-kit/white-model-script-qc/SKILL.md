---
name: white-model-script-qc
description: 使用基于用户提供 QC 0.9.4 的共享 QC 0.9.7 检测单个或多个白模交付包，返回通过、不通过或未完成及原因。可补齐缺失声明；重复帧可调用用户脚本同步修复副本并重新自检，不上传交付件。
---

# 白模交付包自检

使用共享 QC **0.9.7**，基于 `v2b-columnized-qc-pipeline-0.9.4.zip`。恢复原版有效分辨率和放大判定，并修复原生骨架数据和命名读取，补齐实际接触及动作检测；数值阈值及评分与原版一致。原始与当前文件摘要及修改范围见 [provenance.json](references/provenance.json)。不再叠加旧版 0.9.1 的 acceptance 检查或阈值。系统、自检 SKILL、独立脚本使用同一份算法和适配器。

## 使用

需要 Python 3.11+、FFmpeg、FFprobe、与工程匹配的 Blender。默认 Blender 5.2.3；按每包版本选择对应程序，找不到时报告环境未就绪，不认定工程损坏。

```sh
python -m pip install -r <技能目录>/requirements.txt
python <技能目录>/scripts/run_qc.py "交付包.zip" --inspect-only --out "新审查目录"
```

先阅读生成的 `script-review.md` 与包内恢复脚本及其本地模块完整源码。对审查通过的每个 Python 文件传入精确 SHA-256：

```sh
python <技能目录>/scripts/run_qc.py "交付包.zip" --mode machine --native --approved-script-sha256 "64位SHA256" --out "新检测目录"
python <技能目录>/scripts/run_qc.py "批次目录" --input-kind batch --mode machine --native --approved-script-sha256 "64位SHA256" --out "新批次结果目录"
```

哈希参数可以重复。恢复脚本字节变化后重新审查；不执行未经批准的包内代码。`--disable-autoexec` 关闭工程自动脚本，并不隔离显式恢复脚本的权限。Windows 可用 `py -3`；路径含空格要加引号。每个包使用独立进程，复制到新的结果目录后检查，输入保持只读。支持多个 ZIP、交付目录和显式批次目录。同名唯一外层目录可作为传输包装识别，其余多层目录交给原算法判定。

本地人物分割配置见 [vision-runtime.md](references/vision-runtime.md)。它按原算法每 10 帧抽一帧，准备人物可见轮廓，考虑场景前景遮挡；不逐帧渲染全片。检测不会下载模型，不调用豆包。缺分割缓存时保留原版 `alignment_unverified`/待复核告警，不能说轮廓已验证通过，也不额外拦截。

## 重复帧自动修复

检测到重复帧/疑似转帧时，自动调用随附、未改动算法的用户脚本 [fps_restore.py](scripts/fps_restore.py)，在新副本中同步调整三路视频、Blender 工程、JSON、元数据和校验值，再从头自检。每包仅自动修复一次，不强制指定删除槽位，不跳过脚本自身的同步与重建核对。

找不到唯一节律、资源缺失、恢复脚本尚未审查、脚本不支持该工程或修复中断时，保留原因；修复未完成不能沿用原来的通过结论。普通静止画面不直接删帧。其他明确失败仍按原规则返回不通过。

结果绑定 `fps-repaired/包名.zip`，保留修复前后报告和原包。只读 `--inspect-only` 不修复。用户脚本对普通 NLA 片段、部分时间驱动与 JSON 格式有限制，遇到时返回实际原因，不盲目删帧。摘要见 [fps-restore.json](references/fps-restore.json)。

## 缺失声明自动补齐

缺少演员关联、帧率/帧映射或黑边声明时，只复用本次 QC 的实际计算证据补齐。人物关联需算法给出完整且高置信度结果；帧映射需工程与三路视频的帧数、恒定帧率、代表帧人物对应和对比内容均有证据。已有声明保留，由 QC 判定，不猜测或覆盖。证据不足时返回具体问题。

补齐后重新运行声明与关联检查，再按原评分判定。只补齐声明时生成 `supplemented/包名.zip`，逐文件核对工程、视频和恢复脚本内容未变；若同时修复重复帧，使用包含全部修复及补齐结果的 `fps-repaired/包名.zip`。`corrected_package` 绑定新 ZIP 的哈希；通过结论对应这份新包，后续上传使用它。失败或未完成的副本不是通过包。原包保留。

## 判定与返回

- `raw.qc.json` 保存原算法全部指标、问题与帧号；对齐在 `layers.alignment`，不再使用旧的 `layers.acceptance`。
- `result.json`、`summary.json`、`summary.csv` 和 `report.md` 区分 `passed`、`failed`、`incomplete`，保留具体原因与待复核项。
- 原片按对方提供算法严格判定：可信像素估算参与有效分辨率计算，不满足原版高清门槛或命中放大否决项即不通过；不可信估算仍按原版提示，不能伪造证据或放大低清素材凑通过。
- 采用原版评分和其余否决项：缺件、结构不符、重建确实失败或不一致会拒绝；缺声明、原片裁拉放大、配对不一致等按原算法判定。
- 原版告警和“需人工确认”按平台既定规则允许继续；不可称这些项目已完成验证。无分割证据、无重建数值对照等限制仍明确记录。
- 整包检测中断、结果格式无效、未启用原生检查或恢复脚本未审查，记为未完成。原版已捕获的 Blender 重建超时保持 `rebuild_skipped` 告警，不篡改为包损坏。
- 仅明确请求视觉评审时使用 `--mode full`，缺密钥或评审没跑完记为未完成。凭证不进入报告。

退出码：0 机器规则允许通过；1 至少一包明确不通过；2 仅有未完成或命令错误。混合批次按逐包结果查看。

向用户只返回结果、主要问题和文件位置，用普通话说明问题。不要把警告、待复核或未完成说成“所有检查都通过”。本技能不修改原包、不上传、不写正式清单。详细规则见 [algorithm.md](references/algorithm.md)，核验范围见 [validation.md](references/validation.md)。
