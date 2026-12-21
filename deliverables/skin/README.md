# 胡楠原脸与动画皮肤

[四人 Cycles 渲染](cast.jpg) · [正面与侧面](angles.jpg) · [网页实拍](../anatomy/actors.jpg) · [八份模型测量记录](scale.json)

## 几何

来自[胡楠 PR #5 的四份 GLB](https://github.com/7sevenLeaf/zhiwu-roundtable/commit/fef3443c29e0776a483d4ab1c545a962a8bc059e)。旧版对不同轴用了不同缩放系数，还会移动部分眼睑顶点。新版在中性表情下将原脸整体平移，让下颌包住原身体的牙齿。眼周和口周只在边上增加插值点，保留原始面部坐标。后发位置和颈部过渡环仍需适配衣领和身体。原有六个表情通道、身体动作、独立服装和碰撞保留。

| 角色 | 旧版宽度与深度 / 高度 | 正面采样点 | 鼻尖至面颊深度，原版和修正版 | 图 |
|---|---|---:|---:|---|
| 女学生 | 92.6% / 104% | 2,681 | 31.225 mm | [斜侧](student-f.png) · [正面](front/student-f.png) · [侧面](profile/student-f.png) |
| 男学生 | 96.5% / 107% | 2,202 | 31.450 mm | [斜侧](student-m.png) · [正面](front/student-m.png) · [侧面](profile/student-m.png) |
| 女导师 | 98% / 107% | 1,554 | 27.604 mm | [斜侧](teacher-f.png) · [正面](front/teacher-f.png) · [侧面](profile/teacher-f.png) |
| 男导师 | 101% / 109.5% | 2,079 | 23.570 mm | [斜侧](teacher-m.png) · [正面](front/teacher-m.png) · [侧面](profile/teacher-m.png) |

[验证脚本](../../blender/check_face_scale.py)将静止 GLB 平移回原坐标系，用最近邻检查下巴、口周、面颊、鼻梁和眉眼的原始顶点。四个角色合计 8,516 个去重采样点，桌面和手机档各验一遍。误差为文件坐标差，不能解读为真实人体的扫描精度。深度取中部鼻尖最前点和两侧面颊采样区的深度中位数之差，按 0.001 mm 舍入。旧版和新版的头发、颈部及全部新增布线不在此测量范围。

## 材质和渲染

Blender 的 PR5 材质使用原始底色和法线图。Face zones 属性分别控制脸颊/鼻尖/耳廓暖色、收紧后的眼裂高光、唇色与几何皮肤区域，确保发冠与长发保持柔和亚光（粗糙度 0.64–0.80）而不出现塑料反白。皮肤使用 Christensen-Burley 次表面散射、桃绒柔边光（Sheen）和微凹凸，并在颈部边界平滑衰减至与身体皮肤一致的底色和散射参数；颈部过渡环按极角对齐并做四圈拉普拉斯光滑与底边 UV 继承。摄影棚用柔化暖主光、冷补光、轮廓光及漫反射背景。眼球仍是原模型表面表达，视线和眼睛高光的变化有限。网页端使用 Three.js 的近似着色，GLB 在第三方查看器中只保留标准材质。

在仓库根目录运行以下命令。示例使用 Blender 5.3 和 NVIDIA OptiX，无兼容设备时去掉 `--gpu` 即可走 CPU。附带 `--studio` 的命令会另存带相机、背景和灯光的文件，不改写四个源文件。

```sh
python blender/check_face_scale.py
blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python blender/skin_studio.py -- --gpu --width 1280 --samples 64
blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python blender/skin_studio.py -- --gpu --ortho --angle 0 --width 832 --samples 40 --out deliverables/skin/front
blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python blender/skin_studio.py -- --gpu --ortho --angle 90 --width 832 --samples 40 --out deliverables/skin/profile
blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python blender/skin_studio.py -- --gpu --width 1280 --samples 64 --studio artifacts/skin/studio
```
