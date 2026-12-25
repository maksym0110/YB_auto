Model3D 打包工具 / Model3D packing kit
======================================

一个工具完成三件事：打包、写明角色对应谁、自检。通过后给你一个可以直接上传的 ZIP。
One tool packs the shot, asks who each character is, and checks it. When it passes you get a ZIP ready to upload.

第一次使用 / First time only
1. 安装 Python 3.11 以上（python.org，安装时勾选 Add to PATH）和 FFmpeg。
   Install Python 3.11 or newer (python.org; tick "Add to PATH") and FFmpeg.
2. 安装制作工程用的同一版 Blender。
   Have the same Blender version the .blend was made with.
3. 在本文件夹打开命令行，运行： / Open a command window in this folder and run:
   python -m pip install -r requirements.txt

每个镜头 / For each shot
1. 把 .blend（或镜头文件夹、插件导出的 ZIP）拖到 make_package.bat 上。
   Drop the .blend (or the shot folder, or the add-on's ZIP) on make_package.bat.
   也可以运行 / or run: python make_package.py "shot.blend" --source "original.mp4" --name p0a1b2c3d_t001-1
2. 按提示回答：ZIP 名（镜头上显示的）、原片位置、每个角色是原片里的谁。
   Answer what it asks: the ZIP name shown on the shot, the original video, and who each character is in the video.
3. 看到“自检通过”后，上传它给出的 ZIP（在 用户文件夹/Model3D-packages/镜头名/ready）。返修请加 --repair，或 ZIP 名以 -repair 结尾。
   When it says "Passed", upload the ZIP it names (in your user folder, Model3D-packages/<shot>/ready). For a fix add --repair, or type the ZIP name ending in -repair.

没有通过时，它会列出原因。改好工程后再运行一次，不要上传没有通过的包：网站用同一套自检，会拒收。
If it fails it lists why. Fix the work and run it again. Do not upload a package that failed: the site runs the same check and refuses it.
