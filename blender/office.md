# 咨询室与预渲染光照

[日夜环视实录](../deliverables/office/orbit.mp4) · [左侧](../deliverables/office/left.jpg) · [右侧](../deliverables/office/right.jpg) · [手机预览](../deliverables/office/mobile.jpg)

[咨询室源场景](consulting-office.blend)包含木饰面、两侧档案柜、证书与挂画、台灯、百叶窗、绿植、等候座椅和灯具。原来的桌椅、人物与设备仍按会议动态组合。校园窗景单独放在玻璃后方，便于移动相机时产生视差。

## 旋转时如何保持光影连续

- 用 Cycles 将墙面、柜体、地面和装饰品的直接光、漫反射回弹、发光与遮挡烘焙到同一张 UV 贴图。日间与夜间各生成一套。室内模型合并成一个 23,112 三角面的网格，摄像机改变位置时仍能看到正确的遮挡关系。
- 桌心用一张 360° 全景提供环境反射。沿桌沿半径 0.69 米、离地 0.79 米的位置，每隔 22.5° 离线渲染一张完整的经纬全景。每种主题的 16 张全景打包到一张 1024 × 512 图集。
- 桌面的世界坐标决定相邻两个采样位置。视线反射方向决定每张全景内的取样坐标。两份结果按角度混合，第 16 个位置与第 1 个位置首尾相接。旋转不会逐帧加载图片。
- 静态光影已经算好，桌面反射是预计算光场的近似。人物、手势、杯子和电脑等会变化的物件仍由 WebGL 绘制，静态全景里没有动态人物的实时倒影。手机不运行光追，也不开实时阴影贴图。

## 开销与复测

移动档由屏幕宽度不超过 959 CSS 像素或粗指针设备触发。每次冷启动加载七个共用文件（房间、椅子、校园图、衣料、地毯、橡木颜色和细节），再加载当前主题的光照图、中心全景和反射图集。以下统计为提交版本的文件字节数，不含人物、解码器、脚本、网络协议或显存。重新烘焙和编码后数值可能变化。

| 档位 | 光照图 | 橡木图 | 共用 | 日间总量 | 夜间总量 |
| --- | --- | --- | ---: | ---: | ---: |
| 移动 | 1536² | 512² | 617,292 | 901,214 | 854,460 |
| 桌面 | 3072² | 1024² | 925,064 | 1,590,816 | 1,471,250 |

移动端首次从白天切到夜间增加 237,168 字节。只有整套新贴图就绪后才切换灯光。反复切换时以最后一次选择为准，部分加载失败则保留上一套完整环境。材质图缺失时使用备用颜色，房间模型缺失或 WebGL 上下文丢失时释放三维资源并切换到平面画像。电脑上仅水杯使用透射，离屏缓冲区宽高各减半。

运行 `node --test scripts/office.test.mjs` 校验网格、光照 UV、贴图尺寸、着色器通道、日夜加载竞争和移动端每套 1 MiB 的上限。预算按十个文件相加计算。浏览器触屏模拟不能给出实体手机帧率和功耗。

### 复现浏览器画面

在安装 Node.js 22.12+ 并执行 `npm ci` 后，运行 `npm run dev:frontend`，在开发服务器打开 `/scripts/office-preview.html`。该页挂载应用的圆桌组件，固定四人座次。拖动环视，点击右上角切换日夜。`?clean` 隐藏按钮，`?night` 从夜间开始。

自动采集需本机 Edge 和可选的 Playwright，下面的命令不修改锁文件。脚本只监听本机回环地址。省略 `--frames` 可只采六张截图。若要生成视频，还需可用的 FFmpeg 和 libx264。

```sh
npm install --no-save --package-lock=false playwright@1.62.1
node scripts/office-browser.cjs --frames
ffmpeg -framerate 24 -i artifacts/office-browser/frame%03d.jpg -frames:v 192 -vf "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p" -c:v libx264 -crf 16 -preset medium -movflags +faststart -colorspace bt709 -color_primaries bt709 -color_trc bt709 artifacts/office-browser/orbit.mp4
```

脚本检查加载资源清单、3D 降级、标签残线和 WebGL 报错。桌面视口为 1440 × 1080，手机为 390 × 844，像素比为 2。录制使用 960 × 720 画布，日夜各取 96 帧，合成为 8 秒视频。24 fps 是编码帧率。核对构图后再把六张 JPG 和视频从 `artifacts/office-browser/` 复制到 `deliverables/office/`。

## 重建咨询室

直接浏览网页或打开已内嵌八张漫反射贴图的 [Blender 场景](consulting-office.blend) 可跳过以下步骤。重建会覆盖发布资源，请先保存手工修改。下列命令在仓库根目录执行。

### 下载材质并生成网页纹理

准备 Python 3.10+ 和支持 WebP 的 Pillow。下载时需联网访问 [Poly Haven](https://polyhaven.com/our-api)，各套材质的来源和授权见[素材清单](../public/licenses/seminar-models.txt)。

```sh
python -m pip install "Pillow>=10"
python blender/material_sources.py
python blender/pack_surfaces.py
```

第一步从 Poly Haven 查询 13 张 1K 源图的 MD5（12 张 JPG 与一张 16 位 PNG），在 `artifacts/materials/` 复用校验通过的文件，补下载缺失或损坏的贴图。第二步生成 `public/surfaces/` 下的 `oak-512.webp`、`oak-1024.webp`、对应的 `oak-detail-*.webp`、`rug.webp` 和 `cloth.webp`。只更新这些纹理时可跳过 Blender。

| 贴图 | R | G | B |
| --- | --- | --- | --- |
| oak-detail | 橡木高度 | 粗糙度 | 环境遮蔽，预留 |
| rug | 圈绒高度 | 粗糙度 | 明度 |
| cloth | 棉织物明度 | 人字纹明度 | 人字纹法线的 G 分量 |

橡木高度使用 16 位位移 PNG，先归一化再缩放。原 1K 位移 JPG 的亮度只分布在 135 到 141。Three.js r187 的凹凸采样使用 R，粗糙度使用 G。两者可以共用同一个线性数据纹理。木纹颜色单独按 sRGB 处理，覆盖桌心罗盘。

### 重建房间和光照

使用 Blender 5.3，确保 `blender` 在 PATH 中，或用可执行文件的完整路径替换命令名。两个脚本依次尝试 OptiX 和 CUDA，无可用设备时使用 CPU。每条命令成功后再运行下一条。

```sh
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P blender/consulting_office.py
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P blender/office_views.py
python blender/office_pack.py
```

第一步用原始 JPG 和 [材质配方](office_materials.py) 创建 `artifacts/office/office.blend`，烘焙日夜光照并导出 `public/office/shell.glb`。第二步读取新场景，为每种主题渲染一张中心全景和 16 张桌沿全景。第三步生成 `public/office/` 的 WebP 资源，并从原始模型中提取曲木椅。Git 忽略 `artifacts/materials/` 和 `artifacts/office/`。

确认新场景后，用以下命令同步仓库内的源场景，并在已安装前端依赖的环境中验证。

```sh
python -c "import shutil; shutil.copyfile('artifacts/office/office.blend', 'blender/consulting-office.blend')"
node --test scripts/office.test.mjs
npm run build
```
