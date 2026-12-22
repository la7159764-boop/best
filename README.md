# 智晤圆桌

## 角色工作室

[20 位师生的模型和预览](studio/README.md) · [6 份学生精修工程与 4 位老师的制作进度](studio/README.md#在制工程) · [人体比例标定](studio/calibration/)

启动前端后打开 [本地角色图鉴](http://127.0.0.1:5173/studio/)，可切换写实全身与三渲二胸像、旋转查看网格、下载 GLB 或 Blender 工程。工作室资源独立存放，圆桌仍使用现有带骨骼的角色。

本分支通过 79 项前端测试和 217 项后端测试。生产构建通过，仍有压缩后超过 500 kB 的分块提示。[查看模型验证范围](studio/README.md#验证记录)。

## 三维咨询室与圆桌服务

保留桌面与移动端角色、日夜咨询室和起坐动作。生成结果和导出文件用 `generationSource` 和 `ruleFallback` 区分模型原答、改写、本地规则与规则接替。创建、资料更新与推荐使用统一的每周 40 小时上限。暂停和恢复遇到版本冲突时先刷新，并提示用户确认。

## 前后端整合版

本版采用 [三维咨询室前端](https://github.com/la7159764-boop/zhiwu-roundtable/commit/ff6dfeb) 和基于[项目主线](https://github.com/7sevenLeaf/zhiwu-roundtable/commit/e61dc5e) 的国赛修订版后端（c604b93，另整合 6d4529c 的接口和测试修订）。本地与在线圆桌共用每周时间约束的解析规则，支持结案追问、发言反馈、去标识导出和删除同步提示。

解压后按下方[本地启动与真实联调](#本地启动与真实联调)安装依赖。运行 `npm run dev` 同时启动前后端。首次实时推理需另行下载模型权重。只体验本地圆桌与回放可运行 `npm ci` 和 `npm run dev:frontend`。

学业规划访谈仿真 App。产品需求见 [PRD.md](PRD.md)，技术设计见 [TechStack.md](TechStack.md)。

## 胡楠 PR #5 头部与全身骨架

[新版皮肤渲染](deliverables/skin/cast.jpg) · [正面和侧面](deliverables/skin/angles.jpg) · [原模比例验收](deliverables/skin/README.md) · [圆桌实景](deliverables/anatomy/day.jpg) · [可编辑源文件](blender/fullbody/) · [结构、来源与复测说明](deliverables/anatomy/README.md)

网页默认从 `public/anatomy/` 加载四套新模型。四款角色沿用原身体、衣物、骨架及整桌旋转，头部来自胡楠的 [PR #5](https://github.com/7sevenLeaf/zhiwu-roundtable/pull/5)。[查看接缝与身体比对数据](deliverables/anatomy/head-check.json)。Blender 文件包含完整身体、独立布料与碰撞修改器。

## 校园师生与咨询室（历史 PR #5）

[原始建模对照视频](deliverables/campus/original-pr5.mp4)

[四人圆桌](deliverables/campus/day.jpg) · [六种情绪实录](deliverables/campus/replies.mp4) · [四款人物近景](deliverables/campus/actors.jpg) · [百倍模型生成与验收](deliverables/campus/README.md)

## 咨询室与三维圆桌（历史版本）

[日夜环视实录](deliverables/office/orbit.mp4) · [Blender 源场景](blender/consulting-office.blend) · [离线光照说明](blender/office.md)

[观看入座与离席](deliverables/seating-refinement/roundtable.mp4) · [半速落座特写](deliverables/seating-refinement/sit-slow.mp4) · [面部细节](deliverables/seating-refinement/faces.png) · [夜间灯光](deliverables/office/night.jpg) · [手机画面](deliverables/office/mobile.jpg) · [模型与动捕来源](blender/portraits.md) · [历史选版对照](deliverables/frontend-selection/README.md)

进入「新建圆桌」选择学生画像，在「邀请导师」中邀请或移除导师。人物会走到座位、屈膝落座、收椅，离席时起身转向过道。讨论中切换发言人会带动桌面、椅子、人物和道具整体转动，房间保持固定。开启系统的减少动态效果后，人物直接到位。

![咨询室日间画面](deliverables/office/day.jpg)

四套带骨骼的人物模型供 37 个角色使用。场景的曲木椅使用 Scenario 的 Hyper3D Rodin 资产，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 授权。详见[资产来源与调整记录](public/models/rodin-sources.json)。

仓库已包含网页所需的场景和贴图。要重建桌面、地毯和衣料纹理，在仓库根目录安装 `python -m pip install "Pillow>=10"`，依次运行 `python blender/material_sources.py` 和 `python blender/pack_surfaces.py`。前者下载并校验八套 [Poly Haven CC0 材质](public/licenses/seminar-models.txt)，后者用 Pillow 打包 WebP。房间建模、日夜烘焙和反射图生成见[完整重建步骤](blender/office.md#重建咨询室)。

## 本地启动与真实联调

需要 Node.js 22.12+、npm 和 Python 3.10+。在项目根目录安装前后端依赖：

```powershell
npm ci
python -m venv .venv
.venv/Scripts/python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e "./backend[dev]"
```

运行 `npm run dev` 会同时启动真实 FastAPI 后端（`127.0.0.1:8000`）与 Vite 前端，并自动注入本地 `VITE_API_BASE_URL`。命令行的 `--host`、`--port` 等参数会继续转发给 Vite。

```sh
npm run dev
```

首次生成会准备 Qwen2.5-0.5B-Instruct，一键启动默认通过 `https://hf-mirror.com` 下载；可设置 `HF_ENDPOINT=https://huggingface.co` 改用官方源。E5 检索模型可用时自动启用，不可用时使用本地字符向量退化。模型下载期间可正常打开页面，访谈会在后台逐轮生成。完全离线且已有模型缓存时，可设置 `ROUNDTABLE_LOCAL_FILES_ONLY=true`。

首页可体验精选演示，也可新建一位学生与 1–5 位教师的实时圆桌。实时访谈支持多位导师在同一讨论轮回应，前端读取版本化快照，结束后可查看证据并导出 JSON。本机默认保存到 `backend/artifacts/frontend/sessions.json`，服务器模式使用独立的 SQLite 数据库。

服务运行期间可另开终端执行 `python scripts/smoke_real.py`，不使用模型替身，自动验收创建、真实逐轮生成、结果、证据与导出。

只做前端离线开发时运行 `npm run dev:frontend`，此时不注入实时地址，本地模拟与内置回放仍可使用。

```sh
npm run typecheck
npm run build
```

## 实时联调

生产或原生 App 联调时，在项目根目录的 `.env.local` 内设置 `VITE_API_BASE_URL`，值为团队服务的固定 HTTPS 地址，路径以 `/api/v1` 结尾。重新构建并同步原生平台后生效。开发模式的一键启动脚本会自动使用 `http://127.0.0.1:8000/api/v1`；生产构建仍只接受 HTTPS。浏览器预览需服务端允许本地预览源跨域访问，凭据和待确认请求仅留在内存。原生 App 可在重启后恢复本机保存的最近一次提交或场次。

圆桌实时服务和实验室部署统一使用 `collab_mas.frontend_api:create_app`。实验室服务可通过 `/api/v1/server/info` 查看服务状态，接入配置见 [后端环境变量示例](backend/.env.example)。当前圆桌接口目录结构如下：

- `presets` 是预设数组，每项包含 `id`、`title`、`config` 和按学生、教师顺序排列的 `roleIds`。
- `roles` 是角色候选数组，字段按 `RoleSnapshot` 传输；一场支持一位学生和 1–5 位不同教师。
- `fields` 按配置字段名组织。`major`、`goal`、`grade`、`weeklyHours`、`maxTurns` 各有 `required`，可携带 `min`、`max`、`minLength`、`maxLength`。补充字段可选。

## Android 工程

原生工程位于 `android/`。在 Android Studio 中配置 Android SDK Platform 36，并为 Gradle 选择 JDK 21。每次前端更新后，先构建并同步，再打开原生工程。

```sh
npm run android:sync
npm run android:open
```

`android:sync` 将 `dist/` 中的构建产物复制到原生工程。启动 Android Studio 后，选择连接的真机或模拟器运行 App。

Windows 上可将仓库检出到纯英文路径，再运行以下命令，生成位于 `android/app/build/outputs/apk/debug/app-debug.apk` 的调试签名安装包。正式分发由项目组使用自己的签名密钥构建。

```powershell
cd android
.\gradlew.bat :app:assembleDebug
```

## iOS 工程

在 macOS 上配置 Xcode 和团队签名后使用 `npm run ios:sync` 同步资源，通过 `npm run ios:open` 打开工程。手机端导出使用系统分享面板，浏览器预览使用文件下载。
