"""Render seamless 96-frame (4.0s @ 24 fps) Cycles GPU animations of Zhou's 100,000-strand
collarbone-length gentle-breeze physics simulation directly from the saved Blender project."""
from pathlib import Path
import sys, json, time, subprocess, shutil
import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'deliverables' / '周同学精修'
WORK = ROOT / 'artifacts' / 'zhou-detail'

args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else ['preview']
mode = args[0]

scene = bpy.context.scene
r = scene.render
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'OPTIX'
prefs.refresh_devices()
if any(d.type == 'OPTIX' for d in prefs.devices):
    for dev in prefs.devices:
        dev.use = (dev.type == 'OPTIX')
    scene.cycles.device = 'GPU'

scene.cycles.use_denoising = True
scene.cycles.denoiser = 'OPTIX'
scene.cycles.use_adaptive_sampling = True
r.use_persistent_data = True
r.hair_subdiv = 0
r.image_settings.file_format = 'PNG'
r.image_settings.color_mode = 'RGB'
r.resolution_percentage = 100

meta = json.loads((WORK / 'hair_breeze_meta.json').read_text(encoding='utf-8'))
n_frames = meta['n_frames']
n_points = meta['n_points']
fps = int(round(meta['fps']))
mm_buf = np.memmap(WORK / meta['bin_file'], dtype=np.float16, mode='r', shape=(n_frames, n_points, 3))

hair_col = bpy.data.collections['04  锁骨披肩发 · 独立曲线']
obj_by_name = {ob.name: ob for ob in hair_col.objects if ob.type == 'CURVES'}
layer_handles = []
total_curves = 0
for info in meta['layers']:
    ob = obj_by_name[info['obj']]
    geom = ob.data
    cnt = len(geom.points)
    assert cnt == info['point_count']
    rest_b = np.empty(cnt * 3, dtype=np.float32)
    geom.attributes['position'].data.foreach_get('vector', rest_b)
    layer_handles.append((ob, geom, rest_b.reshape(-1, 3), info['point_offset'], cnt))
    total_curves += len(geom.curves)

assert total_curves == 100000
print(f'[Zhou Breeze] Ready: {total_curves:,} strands, {n_frames}f @ {fps}fps, mode={mode}', flush=True)


def apply_frame(f_idx):
    frame_mm = mm_buf[f_idx]
    for ob, geom, rest_b, off, cnt in layer_handles:
        d_mm = frame_mm[off:off + cnt].astype(np.float32)
        d_b = np.empty_like(rest_b)
        d_b[:, 0] = d_mm[:, 0] * 0.001
        d_b[:, 1] = -d_mm[:, 2] * 0.001
        d_b[:, 2] = d_mm[:, 1] * 0.001
        geom.attributes['position'].data.foreach_set('vector', (rest_b + d_b).ravel())
        geom.update_tag()
        ob.update_tag(refresh={'DATA'})
    bpy.context.view_layer.update()


cameras = {int(cam.name.split()[0]): cam for cam in scene.objects if cam.type == 'CAMERA' and cam.name[:2].isdigit()}


def encode_mp4(frame_dir, out_mp4):
    ffmpeg = shutil.which('ffmpeg') or 'ffmpeg'
    cmd = [
        ffmpeg, '-y', '-framerate', str(fps), '-i', str(frame_dir / 'frame_%03d.png'),
        '-c:v', 'libx264', '-profile:v', 'high', '-pix_fmt', 'yuv420p', '-crf', '16',
        '-movflags', '+faststart', str(out_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr)
    print(f'[Zhou Breeze] Encoded {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)', flush=True)


if mode == 'preview':
    scene.camera = cameras[8]
    r.resolution_x, r.resolution_y = 900, 1080
    scene.cycles.samples = 24
    scene.cycles.adaptive_threshold = 0.03
    for f in (0, 24, 48, 72):
        apply_frame(f)
        r.filepath = str(WORK / f'breeze_preview_f{f:02d}.png')
        bpy.ops.render.render(write_still=True)
        print(f'[Zhou Preview] frame {f:02d} done', flush=True)

elif mode == 'closeup':
    scene.camera = cameras[8]
    r.resolution_x, r.resolution_y = 1080, 1296
    scene.cycles.samples = 32
    scene.cycles.adaptive_threshold = 0.025
    frame_dir = WORK / 'breeze_frames_closeup'
    frame_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for f in range(n_frames):
        apply_frame(f)
        r.filepath = str(frame_dir / f'frame_{f:03d}.png')
        bpy.ops.render.render(write_still=True)
        if f % 16 == 0 or f == n_frames - 1:
            print(f'[Zhou Closeup] frame {f:02d}/{n_frames-1} (elapsed {time.time()-t_all:.1f}s)', flush=True)
    for fv in (0, 48, n_frames - 1):
        shutil.copy2(frame_dir / f'frame_{fv:03d}.png', WORK / f'verify_closeup_f{fv:02d}.png')
    encode_mp4(frame_dir, OUT / '周同学 · 10万发丝微风巡回特写.mp4')
    shutil.rmtree(frame_dir, ignore_errors=True)

elif mode == 'fullbody':
    scene.camera = cameras[12]
    r.resolution_x, r.resolution_y = 900, 1664
    scene.cycles.samples = 28
    scene.cycles.adaptive_threshold = 0.028
    frame_dir = WORK / 'breeze_frames_fullbody'
    frame_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for f in range(n_frames):
        apply_frame(f)
        r.filepath = str(frame_dir / f'frame_{f:03d}.png')
        bpy.ops.render.render(write_still=True)
        if f % 16 == 0 or f == n_frames - 1:
            print(f'[Zhou Fullbody] frame {f:02d}/{n_frames-1} (elapsed {time.time()-t_all:.1f}s)', flush=True)
    for fv in (0, 48, n_frames - 1):
        shutil.copy2(frame_dir / f'frame_{fv:03d}.png', WORK / f'verify_fullbody_f{fv:02d}.png')
    encode_mp4(frame_dir, OUT / '周同学 · 全身微风与力学精修展示.mp4')
    shutil.rmtree(frame_dir, ignore_errors=True)
