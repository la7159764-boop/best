# 智晤圆桌 · 角色工作室

6 位学生和 14 位导师各有一套写实全身模型和一套三渲二胸像。可以按下表单独下载，也可以在本地旋转查看。**继续精修请先看[在制工程](#在制工程)**，那里保留了学生的发丝和材质工程，以及老师目前做到的步骤。

![20 位师生的三渲二模型](aty-toon/preview.jpg)

## 在本地查看

在仓库根目录使用 Node.js 22.12 或更新版本。首次运行先执行 `npm ci`，再执行 `npm run dev:frontend`。在终端显示的地址后加上 `/studio/`，默认地址为 <http://127.0.0.1:5173/studio/>。本地查看器需要支持 WebGL 2 的浏览器，无需启动后端。

选中角色后，点「写实全身」或「三渲二胸像」切换风格。拖动旋转，滚轮缩放，双击回到正面。左右方向键换人。「近景」看脸部，「线框」检查网格。底栏可直接下载当前风格对应的 GLB 和 Blender 工程。

## 角色索引

写实全身以米为单位，脚底为零点。胸像使用独立比例，导入同一场景时请先调尺寸并保留顶点色和描边。两套 GLB 都为 Y 轴向上、正面朝 +Z。每个角色的两种风格沿用同一文件名，详见[编号表](cast.json)。

| 角色 | 年级与专业或咨询方向 | 写实全身 | 三渲二胸像 |
| --- | --- | --- | --- |
| 林同学 | 大二 · 软件工程 | [GLB](aty-real/glb/stu-research-eng.glb) · [BLEND](aty-real/blend/stu-research-eng.blend) | [GLB](aty-toon/glb/stu-research-eng.glb) · [BLEND](aty-toon/blend/stu-research-eng.blend) |
| 周同学 | 大三 · 计算机科学与技术 | [GLB](aty-real/glb/stu-postgrad-intern.glb) · [BLEND](aty-real/blend/stu-postgrad-intern.blend) | [GLB](aty-toon/glb/stu-postgrad-intern.glb) · [BLEND](aty-toon/blend/stu-postgrad-intern.blend) |
| 陈同学 | 大二 · 信息管理与信息系统 | [GLB](aty-real/glb/stu-cross-ai.glb) · [BLEND](aty-real/blend/stu-cross-ai.blend) | [GLB](aty-toon/glb/stu-cross-ai.glb) · [BLEND](aty-toon/blend/stu-cross-ai.blend) |
| 苏同学 | 大一 · 人工智能 | [GLB](aty-real/glb/stu-freshman-explore.glb) · [BLEND](aty-real/blend/stu-freshman-explore.blend) | [GLB](aty-toon/glb/stu-freshman-explore.glb) · [BLEND](aty-toon/blend/stu-freshman-explore.blend) |
| 陆同学 | 大三 · 数据科学与大数据技术 | [GLB](aty-real/glb/stu-job-sprint.glb) · [BLEND](aty-real/blend/stu-job-sprint.blend) | [GLB](aty-toon/glb/stu-job-sprint.glb) · [BLEND](aty-toon/blend/stu-job-sprint.blend) |
| 许同学 | 大二 · 自动化 | [GLB](aty-real/glb/stu-paper-start.glb) · [BLEND](aty-real/blend/stu-paper-start.blend) | [GLB](aty-toon/glb/stu-paper-start.glb) · [BLEND](aty-toon/blend/stu-paper-start.blend) |
| 林老师 | 院校与专业定位导师 | [GLB](aty-real/glb/T01_positioning.glb) · [BLEND](aty-real/blend/T01_positioning.blend) | [GLB](aty-toon/glb/T01_positioning.glb) · [BLEND](aty-toon/blend/T01_positioning.blend) |
| 周老师 | 保研推免导师 | [GLB](aty-real/glb/T02_recommendation.glb) · [BLEND](aty-real/blend/T02_recommendation.blend) | [GLB](aty-toon/glb/T02_recommendation.glb) · [BLEND](aty-toon/blend/T02_recommendation.blend) |
| 陈老师 | 考研初试备考导师 | [GLB](aty-real/glb/T03_exam.glb) · [BLEND](aty-real/blend/T03_exam.blend) | [GLB](aty-toon/glb/T03_exam.glb) · [BLEND](aty-toon/blend/T03_exam.blend) |
| 王老师 | 跨专业申请导师 | [GLB](aty-real/glb/T04_cross.glb) · [BLEND](aty-real/blend/T04_cross.blend) | [GLB](aty-toon/glb/T04_cross.glb) · [BLEND](aty-toon/blend/T04_cross.blend) |
| 赵老师 | 科研经历规划导师 | [GLB](aty-real/glb/T05_research.glb) · [BLEND](aty-real/blend/T05_research.blend) | [GLB](aty-toon/glb/T05_research.glb) · [BLEND](aty-toon/blend/T05_research.blend) |
| 孙老师 | 复试与面试导师 | [GLB](aty-real/glb/T06_interview.glb) · [BLEND](aty-real/blend/T06_interview.blend) | [GLB](aty-toon/glb/T06_interview.glb) · [BLEND](aty-toon/blend/T06_interview.blend) |
| 吴老师 | 联系导师与推荐信导师 | [GLB](aty-real/glb/T07_advisor.glb) · [BLEND](aty-real/blend/T07_advisor.blend) | [GLB](aty-toon/glb/T07_advisor.glb) · [BLEND](aty-toon/blend/T07_advisor.blend) |
| 郑老师 | 读博路径导师 | [GLB](aty-real/glb/T08_phd.glb) · [BLEND](aty-real/blend/T08_phd.blend) | [GLB](aty-toon/glb/T08_phd.glb) · [BLEND](aty-toon/blend/T08_phd.blend) |
| 何老师 | 就业与读研权衡导师 | [GLB](aty-real/glb/T09_career.glb) · [BLEND](aty-real/blend/T09_career.blend) | [GLB](aty-toon/glb/T09_career.glb) · [BLEND](aty-toon/blend/T09_career.blend) |
| 许老师 | 心态与时间管理导师 | [GLB](aty-real/glb/T10_wellbeing.glb) · [BLEND](aty-real/blend/T10_wellbeing.blend) | [GLB](aty-toon/glb/T10_wellbeing.glb) · [BLEND](aty-toon/blend/T10_wellbeing.blend) |
| 周教授 · 科研训练 | 本地预设导师 · 科研入门 | [GLB](aty-real/glb/teacher-research.glb) · [BLEND](aty-real/blend/teacher-research.blend) | [GLB](aty-toon/glb/teacher-research.glb) · [BLEND](aty-toon/blend/teacher-research.blend) |
| 陈老师 · 工程实践 | 本地预设导师 · 工程实践 | [GLB](aty-real/glb/teacher-engineering.glb) · [BLEND](aty-real/blend/teacher-engineering.blend) | [GLB](aty-toon/glb/teacher-engineering.glb) · [BLEND](aty-toon/blend/teacher-engineering.blend) |
| 李老师 · 升学规划 | 本地预设导师 · 升学保研 | [GLB](aty-real/glb/teacher-postgrad.glb) · [BLEND](aty-real/blend/teacher-postgrad.blend) | [GLB](aty-toon/glb/teacher-postgrad.glb) · [BLEND](aty-toon/blend/teacher-postgrad.blend) |
| 王导师 · 实习求职 | 本地预设导师 · 实习求职 | [GLB](aty-real/glb/teacher-career.glb) · [BLEND](aty-real/blend/teacher-career.blend) | [GLB](aty-toon/glb/teacher-career.glb) · [BLEND](aty-toon/blend/teacher-career.blend) |

![写实全身模型的正面与侧面](aty-real/preview.jpg)

## 在制工程

6 份学生精修稿可以直接用 Blender 5.3 打开。预览为制作时的多角度渲染，工程可能保留后续调整。建议先另存副本，再修改发丝、衣物和材质。

| 学生 | 多角度预览 | 当前工程 | 制作脚本与中间数据 |
| --- | --- | --- | --- |
| 林同学 | [15 个视角](previews/林同学.jpg) | [精修 BLEND](refined/林同学%20·%20发丝与材质精修.blend) | [制作目录](../blender/lin_detail/) |
| 周同学 | [15 个视角](previews/周同学.jpg) | [精修 BLEND](refined/周同学%20·%20发丝与材质精修.blend) | [制作目录](../blender/zhou_detail/) |
| 陈同学 | [15 个视角](previews/陈同学.jpg) | [精修 BLEND](refined/陈同学%20·%20发丝与材质精修.blend) | [制作目录](../blender/chen_detail/) |
| 苏同学 | [15 个视角](previews/苏同学.jpg) | [精修 BLEND](refined/苏同学%20·%20发丝与材质精修.blend) | [制作目录](../blender/su_detail/) |
| 陆同学 | [15 个视角](previews/陆同学.jpg) | [精修 BLEND](refined/陆同学%20·%20发丝与材质精修.blend) | [制作目录](../blender/lu_detail/) |
| 许同学 | [15 个视角](previews/许同学.jpg) | [精修 BLEND](refined/许同学%20·%20发丝与材质精修.blend) | [制作目录](../blender/xu_detail/) |

4 位老师都有上表中的基础模型。以下精修目录尚未产出独立的精修版 Blender 工程。

| 老师 | 已保存的精修进度 |
| --- | --- |
| [林老师 T01](../blender/t01_detail/) | 有面部拟合、服装模拟、毛发、装配、渲染等脚本，以及贴图和手掌数据 |
| [周老师 T02](../blender/t02_detail/) | 有表面材质脚本、贴图和手掌数据 |
| [陈老师 T03](../blender/t03_detail/) | 有表面材质脚本、贴图和手掌数据 |
| [王老师 T04](../blender/t04_detail/) | 有表面材质脚本、贴图和手掌数据 |

[4 份人体比例标定工程](calibration/)用于检查人物身高和体型，文件名标明标定高度。它们单独保存，未计入 20 位角色。

## 使用范围与依赖

- **网页圆桌**继续使用 [现有带骨骼的角色](../public/anatomy/)。图鉴中的 40 个 GLB 是静态模型，未接入入座、说话和表情动画。侧面、背面和遮挡部分根据正面素材推定，写实贴图会保留部分原始光影。近景请重点检查发际线、颈肩与衣物接缝。
- **继续编辑**可直接打开 BLEND。要从头重建精修结果，还需要参考输入、GNM、GLR 权重及部分离线中间数据。脚本按工序使用 NumPy、SciPy、Blender Python 或 NVIDIA Warp，部分工序读取 `ATY_PHOTOS`、`artifacts/` 并在 `deliverables/` 写入结果。请先检查各脚本的输入输出位置。
- **来源和许可**见各精修目录的 [GNM-LICENSE.txt 示例](../blender/t01_detail/GNM-LICENSE.txt)。这批新增文件保留模型使用的贴图，未另附原始参考照片、第三方推理权重和个人工作目录。再次分发时请分别核对模型、素材和工具的授权。

## 验证记录

- Blender 5.3 在关闭自动执行脚本的情况下逐个打开 50 份工程。全部含网格，引用中的文件贴图均已打包，没有链接外部 Blender 库。
- 在本地 Chrome 中依次加载 40 个 GLB，核对角色与下载路径，并抽查近景、线框和窄屏布局。
- [文件清单](manifest.json)记录 50 份工程、40 个 GLB、28 张图的大小和 SHA-256。完整检出后，在根目录用 Python 3.11 或更高版本运行 `python studio/verify.py`，可复核全部 118 个文件及 GLB 的内嵌资源结构。该命令不调用 Blender。
