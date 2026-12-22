"""Render seamless 96-frame (4.0s @ 24 fps) Cycles GPU animations of the 100,000-strand NVIDIA Warp
gentle-breeze hair physics simulation directly from the final saved Blender project.
Updates all 100,000 CURVES vertices in-place per frame using exact float16 Warp displacement cache.
"""
from pathlib import Path
import sys, json, time, subprocess, shutil
import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'deliverables' / '陈同学精修'
WORK = ROOT / 'artifacts' / 'chen-detail'

NPZ_TO_OBJ = {
    'under': '内层',
    'main': '外层',
    'silk': '折光层',
    'edge': '轮廓短发',
    'fly': '游离细发',
    'fringe': '刘海',
    'fringe_light': '额角轻发',
    'whorl': '后脑交错层',
    'veil': '发旋与细丝',
    'fringe_wisp': '额前碎发',
}

args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else ['preview']
mode = args[0]

scene = bpy.context.scene
r = scene.render

# Enable OptiX GPU
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'OPTIX'
prefs.refresh_devices()
if any(d.type == 'OPTIX' for d in prefs.devices):
    for dev in prefs.devices:
        dev.use = (dev.type == 'OPTIX')
    scene.cycles.device = 'GPU'

scene.cycles.use_denoising = True
scene.cycles.use_adaptive_sampling = True
r.use_persistent_data = True
r.image_settings.file_format = 'PNG'
r.image_settings.color_mode = 'RGB'
r.resolution_percentage = 100

# Load 100,000-strand Warp breeze trajectory
meta = json.loads((WORK / 'hair_breeze_meta.json').read_text(encoding='utf-8'))
n_frames = meta['n_frames']
n_points = meta['n_points']
fps = int(round(meta['fps']))
mm_buf = np.memmap(WORK / meta['bin_file'], dtype=np.float16, mode='r', shape=(n_frames, n_points, 3))

# Cache rest positions for all 10 hair CURVES objects
hair_col = bpy.data.collections['04  肩发 · 独立曲线']
obj_by_name = {ob.name: ob for ob in hair_col.objects if ob.type == 'CURVES'}
layer_handles = []
total_curves = 0
for info in meta['layers']:
    obj_name = NPZ_TO_OBJ[info['npz']]
    ob = obj_by_name[obj_name]
    geom = ob.data
    cnt = len(geom.points)
    assert cnt == info['point_count'], f'Point count mismatch on {obj_name}: {cnt} vs {info["point_count"]}'
    rest_b = np.empty(cnt * 3, dtype=np.float32)
    geom.attributes['position'].data.foreach_get('vector', rest_b)
    rest_b = rest_b.reshape(-1, 3)
    layer_handles.append((ob, geom, rest_b, info['point_offset'], cnt))
    total_curves += len(geom.curves)

assert total_curves == 100000, f'Expected 100000 curves, got {total_curves}'
print(f'[Breeze Render] Ready: {total_curves:,} strands, {n_frames} frames @ {fps} fps, mode={mode}', flush=True)


def apply_frame(f_idx):
    frame_mm = mm_buf[f_idx]
    for ob, geom, rest_b, off, cnt in layer_handles:
        d_mm = frame_mm[off:off + cnt].astype(np.float32)
        # Convert Warp (X, Y_up, Z_front) mm -> Blender (X, -Z, Y) meters
        d_b = np.empty_like(rest_b)
        d_b[:, 0] = d_mm[:, 0] * 0.001
        d_b[:, 1] = -d_mm[:, 2] * 0.001
        d_b[:, 2] = d_mm[:, 1] * 0.001
        cur = rest_b + d_b
        geom.attributes['position'].data.foreach_set('vector', cur.ravel())
        geom.update_tag()
        ob.update_tag(refresh={'DATA'})
    bpy.context.view_layer.update()


cameras = {int(cam.name.split()[0]): cam for cam in scene.objects if cam.type == 'CAMERA' and cam.name[:2].isdigit()}


def encode_mp4(frame_dir, out_mp4):
    ffmpeg = shutil.which('ffmpeg') or 'ffmpeg'
    cmd = [
        ffmpeg, '-y',
        '-framerate', str(fps),
        '-i', str(frame_dir / 'frame_%03d.png'),
        '-c:v', 'libx264',
        '-profile:v', 'high',
        '-pix_fmt', 'yuv420p',
        '-crf', '16',
        '-movflags', '+faststart',
        str(out_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f'ffmpeg failed: {res.stderr}')
    print(f'[Breeze Render] Encoded {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)', flush=True)


if mode == 'preview':
    scene.camera = cameras[8]  # 08 · 人像
    r.resolution_x, r.resolution_y = 900, 1080
    scene.cycles.samples = 24
    scene.cycles.adaptive_threshold = 0.03
    for f in (0, 24, 48, 72):
        apply_frame(f)
        r.filepath = str(WORK / f'breeze_preview_f{f:02d}.png')
        t_f = time.time()
        bpy.ops.render.render(write_still=True)
        print(f'[Preview] frame {f:02d} done in {time.time()-t_f:.2f}s', flush=True)

elif mode == 'closeup':
    scene.camera = cameras[8]  # 08 · 人像
    r.resolution_x, r.resolution_y = 1080, 1296
    scene.cycles.samples = 36
    scene.cycles.adaptive_threshold = 0.022
    frame_dir = WORK / 'breeze_frames_closeup'
    frame_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for f in range(n_frames):
        apply_frame(f)
        r.filepath = str(frame_dir / f'frame_{f:03d}.png')
        t_f = time.time()
        bpy.ops.render.render(write_still=True)
        if f % 12 == 0 or f == n_frames - 1:
            print(f'[Closeup] frame {f:02d}/{n_frames-1} ({time.time()-t_f:.2f}s, elapsed {time.time()-t_all:.1f}s)', flush=True)
    # Save first/mid/last verification copies before cleaning up PNG sequence
    for f in (0, 48, n_frames - 1):
        shutil.copy2(frame_dir / f'frame_{f:03d}.png', WORK / f'verify_closeup_f{f:02d}.png')
    encode_mp4(frame_dir, OUT / '陈同学 · 10万发丝微风巡回特写.mp4')
    shutil.rmtree(frame_dir, ignore_errors=True)

elif mode == 'fullbody':
    scene.camera = cameras[12]  # 12 · 全身展示
    r.resolution_x, r.resolution_y = 900, 1664
    scene.cycles.samples = 32
    scene.cycles.adaptive_threshold = 0.025
    frame_dir = WORK / 'breeze_frames_fullbody'
    frame_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for f in range(n_frames):
        apply_frame(f)
        r.filepath = str(frame_dir / f'frame_{f:03d}.png')
        t_f = time.time()
        bpy.ops.render.render(write_still=True)
        if f % 12 == 0 or f == n_frames - 1:
            print(f'[Fullbody] frame {f:02d}/{n_frames-1} ({time.time()-t_f:.2f}s, elapsed {time.time()-t_all:.1f}s)', flush=True)
    for f in (0, 48, n_frames - 1):
        shutil.copy2(frame_dir / f'frame_{f:03d}.png', WORK / f'verify_fullbody_f{f:02d}.png')
    encode_mp4(frame_dir, OUT / '陈同学 · 全身微风与力学精修展示.mp4')
    shutil.rmtree(frame_dir, ignore_errors=True)

print('[Breeze Render] ALL DONE', mode, flush=True)
