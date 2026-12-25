# Blender 多版本选择

打包与自检使用相同的版本选择代码；自检使用共享 QC 0.9.4 算法。默认版本是 5.2.3，已有 5.3 工程按 5.3 系列处理，系统默认应用不随任务切换。

脚本读取元数据的 blender_version、scene.json 的 blender 以及主工程文件头。文件头只能证明大版本系列，不能据此推断补丁号。多个资料的系列不一致时停止并提示核对配套文件；同系列优先匹配声明的完整版本，其次选择本机同系列补丁版本。没有版本证据时使用配置的默认版本。

自动寻找 PATH、macOS Applications、Windows 常见 Blender 安装目录及技能自己的 tools 目录。只有本机安装目录、命令参数及操作者配置能提供程序路径，不执行交付包里声明的程序路径，也不自动下载安装程序。

不在常见目录时，可一次配置 ~/.white-model/blender-runtimes.json（Windows 的 ~ 是当前用户目录）：

~~~json
{
  "default": "5.2.3",
  "runtimes": {
    "5.2.3": "C:/Program Files/Blender Foundation/Blender 5.2/blender.exe",
    "5.3.0": "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe"
  }
}
~~~

请填真实安装位置。macOS 可填写 .app 路径或其中的可执行文件；也支持相对于配置文件的路径。配置可放其他地方，用 --blender-config "配置.json" 或环境变量 WHITE_MODEL_BLENDER_CONFIG 指定。仅保存程序路径和版本，不涉及 API 凭证。

--blender 是显式指定程序，也会核验版本；不匹配时提示重新选择，不覆盖默认应用。程序只通过 --version 读取实际版本，不依据文件夹名相信版本。

单独安装自检技能时，将同一配置复制到目标机器并改好路径即可，不依赖打包技能。原生自检继续要求 --native，包内恢复脚本仍按完整源码审查和精确哈希批准；自动选择版本不会自动批准脚本。非原生机器检测和仅输出审查材料时不启动 Blender。

缺少版本、启动被拦截或版本资料冲突属于运行未完成，报告保留原因；不得改称工程损坏或篡改原算法分数。打包仍只检查必需文件与 JSON，不自动增加重建校验；上传仍不启动 Blender。
