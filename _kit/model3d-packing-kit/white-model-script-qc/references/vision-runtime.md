# 本地人物轮廓识别环境

QC 0.9.4 的人物轮廓来自本地 TorchVision Mask R-CNN，不调用云服务。仅安装 NumPy 的轻量环境不能完成新增对齐度检查。

先在技能使用的同一 Python 环境安装 `requirements-vision.txt`。不同操作系统请使用与本机平台匹配的 PyTorch/TorchVision 组合；安装成功后再运行检测。模型权重需要放在操作者控制的目录，不能读取交付包提供的可执行模型或任意 Python 代码。

可显式运行一次以下命令准备模型；只有这条准备命令会下载模型，检测过程不会下载：

```sh
python <技能目录>/scripts/prepare_vision.py --out "技能目录之外的模型目录"
```

脚本从当前 TorchVision 的官方模型注册表读取 COCO_V1 地址及 SHA-256 前缀，下载后核对前缀并保存完整摘要。已经正确下载过的模型直接复用；不会覆盖同名校验失败的文件。模型放在外部目录，不打进技能 ZIP。也可以在另一台联网机器准备后，把模型及旁边的 JSON 摘要复制到离线机器。

设置 `VMP_QC_PERSON_WEIGHTS` 为本地配套权重文件路径：

Windows PowerShell：

```powershell
$env:VMP_QC_PERSON_WEIGHTS = 'D:\white-model-tools\models\maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth'
```

macOS / Linux：

```sh
export VMP_QC_PERSON_WEIGHTS='/absolute/path/models/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth'
```

上面的文件名是本次核对的官方 COCO_V1 名称；若本机注册表更新，以准备命令实际返回的 `weights` 路径为准。权重与模型结构必须匹配。检测程序不自动下载或从交付包查找模型；缺权重或无法载入会在结果中说明“人物轮廓检查未完成”，按原版输出对齐未核实及待复核，不单独阻断；不能称人物轮廓已通过。实际加载的模型及文件摘要保存在检测证据中，便于两台机器核对是否使用同一识别环境。

再按 SKILL.md 的原生检查命令执行。`--mode machine` 仍不调用豆包视觉；本地人物分割与豆包评审是两种不同的检测步骤。

适配器调用原版 render/segment，在每个包专用的新临时目录准备缓存，不读取包内或旧批次缓存。按每 10 帧采样，不沿用旧版 5 帧策略。
