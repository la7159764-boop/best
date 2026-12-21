# 智晤圆桌人物与场景

## 当前网页使用的模型

四份输入均取自项目提供的 ZIP 内的 `base_basic_pbr.glb`。每个原始网格有 100 万个三角面。Blender 合并贴图接缝、清理孤立碎片、保留骨架和纹理，再输出 Draco 压缩的两档 GLB。移动端用 1024 像素颜色贴图，桌面端另有 1024 像素法线贴图和 2048 像素颜色贴图。人物姿势由运行时统一计算，不自动播放随包动作。

| 输入文件名前缀 | 用途 | 桌面端 | 手机端 |
| --- | --- | --- | --- |
| 0d6cdd | 女学生 | [student-f](../public/models/student-f.glb) | [student-f](../public/models/mobile/student-f.glb) |
| 1a51d2 | 男学生 | [student-m](../public/models/student-m.glb) | [student-m](../public/models/mobile/student-m.glb) |
| 152fff | 女导师 | [teacher-f](../public/models/teacher-f.glb) | [teacher-f](../public/models/mobile/teacher-f.glb) |
| 263ff6 | 男导师 | [teacher-m](../public/models/teacher-m.glb) | [teacher-m](../public/models/mobile/teacher-m.glb) |

[人物配置表](../src/services/cast.json)把 14 位学生和 23 位导师映射到这四个模型。角色沿用各自的画像、姓名和声线。同一模型可由多位角色复用，每人独立控制姿态、服装色调和朝向。每张 640 × 640 WebP 头像由相应模型渲染。没有 WebGL 时使用这些头像。

[动作控制](../src/components/seminar/seating.ts)以椅子为局部坐标原点。邀请时人物迈步、侧移、屈膝和收椅，移除时先退椅起身，再转身离开。完整入座用时 3.38 秒，离座用时 3.13 秒。支撑脚约束骨盆高度，双腿按各自大腿与小腿长度求解膝盖位置。启用系统的减少动态效果后立即落座或移除。发言轮换时桌面、道具和坐席共用旋转组，房间与摄影机保持独立。

## 真人动作与面部细节

起坐使用 [CMU Graphics Lab](https://mocap.cs.cmu.edu/) 的 [143_18.c3d](https://mocap.cs.cmu.edu/subjects/143/143_18.c3d)，采样率为 60 Hz。对比了 [113_15.c3d](https://mocap.cs.cmu.edu/subjects/113/113_15.c3d)，后者更多地借助手臂支撑。实际采用前者的第二次起坐。提取器读取骨盆、肩、肘、腕、前额和踝部标记，在角色局部坐标系去除噪声并提取控制曲线。入座取第 390 至 534 帧，起身取第 558 至 678 帧，两组都按从站姿到坐姿的方向存储。运行时用三次插值播放。

步行与椅子位置根据房间尺寸计算，前倾角按圆桌净空缩小。坐稳后左右臂错开抬起，先屈肘再将手移到桌面上。中途取消邀请时从当前进度退出。源文件无需随网页发布。若需重建，安装 Python 包 ezc3d、numpy 和 scipy，在仓库根目录执行以下命令。

```powershell
New-Item -ItemType Directory -Force artifacts/refine
curl.exe -fsSL https://mocap.cs.cmu.edu/subjects/143/143_18.c3d -o artifacts/refine/143_18.c3d
python blender/seat_capture.py artifacts/refine/143_18.c3d
```

Blender 在减面前细化眉骨、上下眼睑、鼻梁、鼻翼和唇部曲面。面部权重在桌面版减面时优先保留五官，移动版在此基础上再次简化。运行时使用与眼位和嘴角绑定的着色细节来补充虹膜反光、唇内阴影和说话时的牙齿明暗。每人的三角面预算保持桌面 122,000、手机 35,000。

## 咨询室与旧版工坊

当前咨询室采用 [Blender 场景与离线光照](office.md)，只保留原来的曲木椅。旧版[工坊资产](../public/models/rodin-studio.glb)包含 Scenario 发布的五件 Hyper3D Rodin 模型。曲木椅按座位实例化，飞机、相机、机器人和越野车固定在两侧展柜。室内结构、拱窗、展柜、灯光与地毯通过 Three.js 搭建，保留校园窗景。源资产、生成模型标识及 SHA-256 见[逐件来源](../public/models/rodin-sources.json)。Scenario 的资产按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用，改动和署名见[资源说明](../public/licenses/seminar-models.txt)。

## 重新导出

现有 Git 资产可以直接启动。更换模型时，在仓库根目录使用 Blender 5.3 和四个输入压缩包。先设置环境变量 `CAST_ZIP_DIR` 指向压缩包所在目录。中间文件放在 Git 忽略的 `artifacts/seat/`。场景脚本可按校验值复用本地文件，缺失时从固定版本下载。

```powershell
$blender = 'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
& $blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P blender/campus_cast.py -- $env:CAST_ZIP_DIR
& $blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P blender/cast_portraits.py
& $blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P blender/rodin_studio.py
node --test scripts/cast.test.mjs scripts/mobile-stage.test.mjs scripts/portraits.test.mjs
```

## 旧版资产

原来的独立 Blender 工程、16 骨骼网格和构建脚本仍保存在仓库。旧版 GLB 不打进当前发布包。若重新运行 `portraits.py`，它会覆盖同名缩略图，随后需要重新运行 `cast_portraits.py` 恢复当前头像。
