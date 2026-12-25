# 判定标准 v0.9.4（当前）

相对 [v0.9.3](qc-rules-v0.9.3.md) 的差异，完整判据的正本仍是 [v0.9.0](qc-rules-v0.9.0.md)。
本版改一处：重建测试的两项判否恢复为不予接收。

## 1. `rebuild_failed`、`rebuild_mismatch` 恢复为不予接收

交付包必须自带重建能力：只拿 `scene.json` 和 `reconstruct.py`，没有主工程也能把场景还原出来。
v0.8.3 及以前这两项都判 0 分（见 [v0.8.3](qc-rules-v0.8.3.md) 第一节）。v0.9.0 对齐甲方口径时
`FATAL_IDS` 只留了缺件和结构不规范，这两项既不在不予接收里、也不在一票否决里，被当作内部附加项降为告警，
只把 D1 封顶到 4 分。`--no-vlm` 下其余三个维度都是 5 分，总分 0.2×4 + 0.8×5 = 4.8，取半档后是 5.0——
`scene.json` 完全重建不出来的包也能拿满分、进交付。v0.9.0 文档的降级清单里没有列这两项，属于漏记。

| 判定项 | 条件 | v0.9.3 | v0.9.4 |
| --- | --- | --- | --- |
| `rebuild_failed` | `reconstruct.py` 跑不通，或退出码 0 却没生成重建产物 | 告警（D1 封顶 4） | 不予接收（0 分） |
| `rebuild_mismatch` | 重建产物与主工程逐帧比对：对象缺失、世界矩阵差超过 1e-4、可见性或渲染设置（分辨率、帧率）不一致 | 告警（D1 封顶 4） | 不予接收（0 分） |

和缺件一样，命中后不再调豆包看画面。不变的几项：

- `rebuild_camera_mismatch`（info）：只有相机与 `.blend` 对不上、其余对象完全一致，按原片被裁剪交给原片规则判，
  这里不重复罚。相机单独统计，不影响 `rebuild_mismatch` 的判定。
- `rebuild_unverified`（告警）：能重建，但没做成逐帧比对——没有主工程 `.blend`、`reconstruct.py` 不带 probe 模式，
  或 probe 本身失败。这类只能确认「能重建」，`rebuild_mismatch` 无从判起。
- `rebuild_skipped`（告警）：重建测试没执行。

## 2. Blender 没跑完不算重建失败

此前 Blender 超过 `REBUILD_TIMEOUT_S = 600` 秒未完成、或可执行文件起不来，也记成 `rebuild_failed`。
它升到 0 分后，机器负载或环境问题会把好包判死，与「质检超时只说明没跑完，不按不予接收处理」的既有约定冲突。
本版把这两种情况改记 `rebuild_skipped`（告警，消息写「重建未跑完：…」），只有 Blender 正常退出、
脚本自己报错或没产出重建文件才判 `rebuild_failed`。

## 本版改动的常量

| 常量 | v0.9.3 | v0.9.4 | 位置 |
| --- | --- | --- | --- |
| `FATAL_IDS` | `manifest_incomplete` `package_structure` | 加 `rebuild_failed` `rebuild_mismatch` | `qc/score.py` |
| Blender 超时、启动失败 | `rebuild_failed` | `rebuild_skipped` | `qc/manifest.py` `rebuild_test` |

## 影响估计（未重跑）

本机没有 v0.9.x 的批次库。参考 v0.7.1（当时这两项就是 0 分）的全量结果：1607 条（xuedong 615、bingzi 992）里
`rebuild_failed`、`rebuild_mismatch` 都是 0 条；bingzi 的 992 条全是 `rebuild_unverified`——它的 `reconstruct.py`
不带 probe 模式，只能验证到能重建，`rebuild_mismatch` 对 bingzi 不起作用。xuedong 2026-11-30 两份清单
（交集 269、审核表 pass 2089）抽查的 `reconstruct.py` 都带 probe 模式，会做完整的逐帧比对。
