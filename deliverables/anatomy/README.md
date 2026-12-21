# 胡楠 PR #5 头部移植与 Blender 材质预览

身体基线为 [6dfac1c](https://github.com/la7159764-boop/zhiwu-roundtable/commit/6dfac1c5d604735d8cb22fb17a129b288f24a6e4)。四个头部分别取自 [胡楠提交的 fef3443](https://github.com/7sevenLeaf/zhiwu-roundtable/commit/fef3443c29e0776a483d4ab1c545a962a8bc059e)。生成器读取仓库的 `public/models/*.glb` 并校验四个源文件的 Git 对象 ID。当前角色使用 `public/anatomy/` 与 `public/anatomy/mobile/`。

[新版皮肤与比例验收](../skin/README.md) · [正面和侧面](../skin/angles.jpg) · [原始模型视频](../campus/original-pr5.mp4) · [上一版双视口截图](contact.jpg) · [基线比对](head-check.json)

## 仅调整头部与颈部连接

| 角色 | 裁切清理后的头部三角面 | 桌面修形后 | 增幅 | 移动修形后 |
|---|---:|---:|---:|---:|
| 女学生 | 73,291 | 76,021 | 3.72% | 74,724 |
| 男学生 | 50,495 | 52,820 | 4.60% | 51,868 |
| 女导师 | 42,160 | 44,448 | 5.43% | 43,520 |
| 男导师 | 37,943 | 40,073 | 5.61% | 39,322 |

- 按眼线、两眼中心和唇缝定位。裁切时排除旧衣领，将下垂发束的运动部分分配给上背。沿颈部边缘补过渡环，继承原身体的蒙皮和张口时喉部的位移。女导师后颈有一段由长发遮挡的补弧。头身是不同材质的独立网格，极近距离仍可能辨认接缝。
- 参照[眼睑解剖](https://www.ncbi.nlm.nih.gov/sites/books/NBK482304/?report=reader)，保留原眼眶顶点，只在同向面之间平滑局部法线，让上睑下移幅度大于下睑上移幅度。眼睛、睫毛、发型与眼镜沿用投稿的表面与纹理。虹膜区域由原眼骨牵引，不重复叠加旧眼球。眨眼按表面形变实现，闭眼时存在纹理压缩的局限。
- 参照[口轮匝肌](https://www.ncbi.nlm.nih.gov/books/NBK545169/)和[颞下颌关节](https://www.ncbi.nlm.nih.gov/books/NBK538486/)，沿实际唇缝分离上下唇，调整收唇、口角向外上方牵拉和下颌旋转前移的形变终点。保留原牙齿、舌头和语音时序。原 Blender 体表的六个表情形变用作方向与活动范围对照，具体幅度按各自五官适配。
- [比对脚本](../../blender/check_transplant.py)核对 8 个 GLB 的骨骼、逆绑定、衣鞋与口腔网格、顶点属性、形变、贴图和身体顶点数据。身体采样截止位置为各自颈部截面最高点下方 65 mm。动态测试在左右转头、张口和起坐组合下逐点检查接缝重合误差，并对两档模型执行入座与离座轨迹测试。肌群对照适用于动画表现，未进行医学级组织仿真。

## 查看与复测

[上一版材质预览（40 秒）](material-preview.mp4) · [网页日景](day.jpg) · [夜景](night.jpg) · [四人近景](actors.jpg) · [手机模拟](mobile.jpg) · [复测数据](audit.json)

历史视频记录修正脸型前的版本。视频来自 Blender 5.3 的两个 Material Preview 视口，左侧为完整站姿，右侧为头肩特写。两侧显示同一个角色。全身视口每段绕行一周，面部视口在两侧约 45° 之间转动。每段包含眨眼、微笑、开口和收唇。视频按 24 fps 逐帧采集，1920 × 1080，共 960 帧，无音轨。没有把布料模拟速度或视口刷新速度当作实时帧率。

| 起点 | Blender 文件 | 身高设定 | 两眼骨中心间距 | 桌面三角面 | 手机三角面 |
|---|---|---:|---:|---:|---:|
| 00:00 | [女学生](../../blender/fullbody/student-f.blend) | 164 cm | 60.5 mm | 156,201 | 103,608 |
| 00:10 | [男学生](../../blender/fullbody/student-m.blend) | 176 cm | 63.2 mm | 158,040 | 87,182 |
| 00:20 | [女导师](../../blender/fullbody/teacher-f.blend) | 167 cm | 61.4 mm | 166,596 | 83,220 |
| 00:30 | [男导师](../../blender/fullbody/teacher-m.blend) | 179 cm | 65.3 mm | 236,006 | 97,881 |

四个文件均内嵌贴图。打开后可用 Z 菜单选择材质预览。切换叠加层可查看骨架，在对象数据属性中选中 HeadPR5 可调节六个面部形态键，Dermis 和 Garment 沿用原身体肌群控制。Garment 有独立蒙皮、布料模拟和 1.8 mm 厚度。原身体皮肤先参与碰撞，后面的 Under clothing 修改器遮住衣服里面的面。调整服装时可单独关闭这个遮罩。身体碰撞外距 3 mm，服装碰撞与自碰撞间距均为 3 mm。已逐个打开四份文件试算前五帧并核对顶点有限值，整段动态接触仍需按具体动作复核。

## 骨架和形变

- [243 根骨骼](../../blender/anatomy.py)包括变形骨、面部和辅助控制。由 MPFB 默认骨架扩展而来。胸腰段与颈段按 24 个可动椎体分段，增加肋骨、腕骨、跗骨和跖骨。网页用逆运动学定位脚踝和膝盖，独立控制肩带、前臂旋转、手腕与手指。骨架数量和医学关节总数的定义不同。
- [428 条连接记录](../../blender/articulations.json)逐条标出连接部位、从属控制和运动方式。左右小关节、肋骨连接、颅面连接、牙槽连接分别记数。固定连接继承所属骨的变换，复合关节可共用同一控制。这是动画映射表，不代表 428 个独立自由度或经医学鉴定的完整关节清单。
- 头部使用投稿的基础色、法线与粗糙度纹理，牙齿和舌头独立。六个面部形态键控制眨眼、张口、微笑、噘唇、抬眉和横向展唇。另有左右肩、上臂、前臂、大腿、小腿共十个肌群表面形态键。模型用于角色动画，不包含逐块肌肉的解剖实体、肌腱和组织力学。
- 网页采用独立服装网格、预留间距、蒙皮和形态键。Blender Cloth 求解器仅在 Blender 中运行。数值为模型设定与文件测量结果，不能用来判断真实个人的身体状况。高模预览下拉框中的历史 PR #5 仍指向旧版，和本次四个可编辑的源文件分开保留。

## 参考资料与来源

[关节的分类与统计口径](https://my.clevelandclinic.org/health/body/25137-joints) · [关节结构分类](https://openstax.org/books/anatomy-and-physiology-2e/pages/9-1-classification-of-joints) · [脊柱](https://www.ncbi.nlm.nih.gov/books/NBK525969/) · [肋骨](https://teachmeanatomy.info/thorax/bones/ribcage/) · [颅骨](https://teachmeanatomy.info/head/osteology/skull/) · [肩部肌群](https://www.ncbi.nlm.nih.gov/books/NBK534836/) · [手部](https://www.ncbi.nlm.nih.gov/books/NBK279362/) · [足踝](https://www.ncbi.nlm.nih.gov/books/NBK624283/) · [眼睑](https://www.ncbi.nlm.nih.gov/sites/books/NBK482304/?report=reader) · [口轮匝肌](https://www.ncbi.nlm.nih.gov/books/NBK545169/) · [Blender 布料碰撞](https://docs.blender.org/manual/en/5.3/physics/cloth/settings/collisions.html)

身体基网、权重、服装和原始形态键来自 [MPFB 数据](https://github.com/makehumancommunity/mpfb2/tree/232321450cb8f1090efb30dd70465c6749dc94d6/src/mpfb/data) 和 [MakeHuman 资源库](https://static.makehumancommunity.org/assets/assetpacks.html)。[来源清单](../../public/licenses/seminar-models.txt)列明了系统资产、MRT 西装及 Mika Suominen 面部形态键。历史对照使用[胡的 PR #5 原始坐姿模型](../campus/original-pr5.mp4)。

## 从仓库根目录复现

已有源文件可以直接打开。以下前四条命令用于重新下载素材并覆盖生成的角色与连接表，运行前保存自己对模型的编辑。使用 Blender 5.3、Python、FFmpeg 和 Node。

```sh
python -m pip install requests Pillow numpy scipy
python blender/human_sources.py
python blender/joint_map.py
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python blender/anatomy.py --
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python blender/check_anatomy.py
blender --factory-startup --disable-autoexec --window-geometry 40 40 1920 1080 --python-exit-code 1 --python blender/material_preview.py --
ffmpeg -framerate 24 -i artifacts/material-movie/%04d.png -frames:v 960 -vcodec libx264 -preset veryfast -crf 16 -pix_fmt yuv420p -movflags +faststart -an material-preview.mp4
python blender/check_transplant.py
python blender/check_face_scale.py
npm ci
node --test --test-concurrency=1 scripts/*.test.mjs
npm run build
```

请在新开的 Blender 进程中运行录制脚本，它会依次载入文件并在完成时退出。只试拍四个角度可在最后的 `--` 后附加 `--sample`。录制时保持窗口可见。脚本在当前录制进程中将视口标题栏切换成紧凑版，保留 Blender 原生着色模式选择器和右侧修改器面板。
