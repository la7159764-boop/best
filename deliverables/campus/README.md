# 校园师生 · PR #5 集成验收

[四人日景](day.jpg) · [夜景](night.jpg) · [手机模拟](mobile.jpg) · [14 秒动作](replies.mp4) · [动作分镜](gestures.jpg) · [女导师桌面高模](desktop-master.jpg) · [移动高模](mobile-master.jpg)

[胡的 PR #5](https://github.com/7sevenLeaf/zhiwu-roundtable/pull/5) 取自 [fef3443](https://github.com/7sevenLeaf/zhiwu-roundtable/commit/fef3443c29e0776a483d4ab1c545a962a8bc059e)。四个桌面 GLB 与该提交逐字节一致。合入[断点 03](https://github.com/la7159764-boop/zhiwu-roundtable/commit/e17dfbbe1982472c4b4f4a7aa34e56f29307284d) 的动作和场景后，按坐姿绑定空间重定向起坐、手势、眨眼与口型。37 个身份共享四种体型。

| 角色 | 桌面实时三角面 | 桌面高模 | 移动实时三角面 | 移动高模 |
|---|---:|---:|---:|---:|
| 女学生 | 198,022 | 19,802,200 | 34,996 | 3,499,600 |
| 男学生 | 136,034 | 13,603,400 | 34,998 | 3,499,800 |
| 女导师 | 114,082 | 11,408,200 | 35,000 | 3,500,000 |
| 男导师 | 116,480 | 11,648,000 | 35,000 | 3,500,000 |

## 画质与取舍

- 保留基础色、切线法线、金属度与粗糙度三张 PBR 图。桌面每张 2048²，移动 1024²。移动版合并位置、UV 和蒙皮一致的顶点，保护五官与纹理接缝。初版在额头和衣领出现三角斑，改用接缝约束后重做了移动网格及高模。
- 网页着色器使用棉针织与羊毛的颜色、微法线和粗糙度差异，按部位和明度区分衬衫、西服、裙裤。保留眼镜、毛发、眼唇的原图。皮肤用绑定空间微纹理、局部高光和暖色边缘近似散射。沿用断点的局部粗糙度响应斜率 0.80。着色增强在网页运行，单独导入 Blender 时只带原始 PBR 图。
- 每条边分成十段，每个三角形重建为一百个，切平面投影最大偏移 0.6 mm。细分改善曲面采样，源图分辨率保持不变。部分源 UV 退化，极近景仍可能出现纹理拉伸。独立核验确认八组均精确百倍，无零面积几何面，16 关节、逆绑定矩阵、材质与贴图逐组一致。见[桌面记录](desktop-audit.txt)与[移动记录](mobile-audit.txt)。
- 八份高模共 2,888,911,904 字节，只在本地开发预览单独加载。多人场景使用实时网格。桌面四个模型合计约 74 MB，移动约 15 MB，首次下载速度受网络影响。
- 视频按每秒 24 帧采集，共 336 帧，无音轨。依次展示平静阐述、好奇追问、兴奋分享、温和鼓励、专注分析、谨慎回应。口型由示例文本驱动。视频帧率不代表设备性能。手机使用浏览器模拟，真机与连续在线语音打断待测。

## 复现

在仓库根目录执行，使用 Node 22.12+ 和带 NumPy 的 Python。实时模型已随仓库提供。只有重新减面时才需先安装 ImageMagick 7 并运行 `node scripts/campus-mobile.mjs`。

```sh
npm ci
node scripts/cast-masters.mjs
python blender/verify_masters.py
node --test --test-concurrency=1 scripts/*.test.mjs
npm run build
npm run dev:frontend
```

打开开发服务器上的 `/scripts/emotion-preview.html`，选择人物、网格和景别。高模目录为 `artifacts/masters/`，保留其中的 `mobile/` 子目录。实测女导师两档均可用 Chrome 加载。浏览器复验需要 Playwright 和本地 Edge，也可设置 `OFFICE_BROWSER=chrome`。

```sh
node scripts/office-browser.cjs
node scripts/campus-browser.cjs
node scripts/campus-browser.cjs --mobile
node scripts/campus-browser.cjs --masters
node scripts/campus-browser.cjs --movie
ffmpeg -framerate 24 -i artifacts/campus/frame%03d.jpg -vcodec libx264 -pix_fmt yuv420p -movflags +faststart -crf 17 -an replies.mp4
```
