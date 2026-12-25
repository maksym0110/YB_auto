# 三步骤脚本

三个 SKILL 都已有实际脚本。统一入口 `scripts/workflow.py` 只调用这些脚本，不复制或修改算法。分发包根目录的 `white-model.py` 是相同入口，Windows 用 `py -3` 替换 `python`。

```sh
python white-model.py pack "工程.blend" --source "原视频.mp4" --white-model "白模视频.mp4" --out "打包输出"
python white-model.py qc "交付包.zip" --mode machine --out "新的自检目录"
python white-model.py configure
python white-model.py inspect --package "交付包.zip"
python white-model.py upload --package "交付包.zip" --metadata-file "电影资料.json"
```

打包不运行完整 QC 或 Blender 重建；只复核文件和 JSON。自检按原脚本执行，机器模式不调用视觉 API。完整模式、重建脚本审查、工具参数仍遵循 `white-model-script-qc/SKILL.md`。机器检测执行完成与交付验收通过分开说明，不能把原算法“需人工确认”说成接受。

上传会自动检查文件和 JSON、获取包内资料，缺少电影中英文名或年份才提示补齐；不要求完整自检凭据，也不重复运行完整 QC。凭证只配置一次，后续自动复用。平台在审核后推送前进行的检测由平台负责，不能把上传成功说成远端交付成功。

每一步独立选择是否运行，不在打包后自动上传。补充电影资料示例：

```json
{"movie_title_zh":"电影中文名","movie_title_en":"English Title","release_year":2026}
```

如果不想再次寻找打出的 ZIP，可用打包运行目录或该目录的 `result.json`：

```sh
python white-model.py qc --from-pack "打包输出/run-日期-编号" --mode machine --out "新的自检目录"
python white-model.py upload --from-pack "打包输出/run-日期-编号" --metadata-file "电影资料.json"
```

入口只核对该记录确实打包成功，且文件大小、SHA-256 与记录一致；这不是新的 QC 或封签要求。文件移动后直接传实际 ZIP 路径即可。原始三个脚本与旧版上传入口继续可用。`python white-model.py <步骤> --help` 显示该步骤全部参数。
