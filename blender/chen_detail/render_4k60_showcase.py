"""Render a seamless 4K 60fps 10-second (600 frames) full-body 360-degree showcase video
with synchronized 100,000-strand NVIDIA Warp gentle-breeze physics from the saved Chen blend file.
Resolution: 2160 x 3840 (Vertical 4K), 60 fps, 600 frames, exact seamless loop (1 rotation + 2 breeze cycles).
"""
from pathlib import Path
import sys, json, time, math, subprocess, shutil
import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'deliverables' / '陈同学精修'
WORK = ROOT / 'artifacts' / 'chen-detail'
FRAME_DIR = WORK / 'showcase_4k60_frames'
FRAME_DIR.mkdir(parents=True, exist_ok=True)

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

args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else ['full']
mode = args[0]
start_f = int(args[1]) if len(args) > 1 else 0
end_f = int(args[2]) if len(args) > 2 else 600

TOTAL_FRAMES = 600
FPS = 60
SAMPLES = 14

scene = bpy.context.scene
r = scene.render
r.engine = 'CYCLES'
r.resolution_x = 2160
r.resolution_y = 3840
r.resolution_percentage = 100
r.image_settings.file_format = 'PNG'
r.image_settings.color_mode = 'RGB'
r.image_settings.compression = 15
r.use_persistent_data = True
# 100,000 strands already have 40-42 control points each; hair_subdiv=0 keeps full 4K smoothness at 2x OptiX speed!
r.hair_subdiv = 0

scene.cycles.samples = SAMPLES
scene.cycles.use_auto_tile = False
scene.cycles.use_denoising = True
scene.cycles.denoiser = 'OPTIX'
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.036
scene.cycles.max_bounces = 4
scene.cycles.diffuse_bounces = 2
scene.cycles.glossy_bounces = 2
scene.cycles.transmission_bounces = 3
scene.cycles.transparent_max_bounces = 8

prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'OPTIX'
prefs.refresh_devices()
if any(d.type == 'OPTIX' for d in prefs.devices):
    for dev in prefs.devices:
        dev.use = (dev.type == 'OPTIX')
    scene.cycles.device = 'GPU'

# 360-degree studio setup: hide single-sided L-backdrop, add radial shadow-catcher floor + balanced rear fill light
backdrop = bpy.data.objects.get('无缝影棚')
if backdrop is not None:
    backdrop.hide_render = True
    backdrop.hide_viewport = True

bpy.ops.mesh.primitive_circle_add(vertices=96, radius=14.0, fill_type='NGON', location=(0.0, 0.0, 0.0))
floor = bpy.context.active_object
floor.name = '4K360影棚柔光地板'
floor.is_shadow_catcher = True

fill_d = bpy.data.lights.new('4K360背面柔光', 'AREA')
fill_d.energy = 72.0
fill_d.color = (1.0, 0.985, 0.97)
fill_d.shape = 'RECTANGLE'
fill_d.size = 2.4
fill_d.size_y = 2.4
fill_obj = bpy.data.objects.new('4K360背面柔光', fill_d)
scene.collection.objects.link(fill_obj)
fill_obj.location = (0.2, 2.8, 1.95)
fill_obj.rotation_euler = (Vector((0.0, 0.0, 1.15)) - fill_obj.location).to_track_quat('-Z', 'Y').to_euler()

# Dedicated 4K vertical turntable camera (exact head-to-sole studio framing at every angle)
cam_data = bpy.data.cameras.new('Showcase4KCam')
cam_data.type = 'ORTHO'
cam_data.ortho_scale = 1.785
cam_data.clip_start = 0.1
cam_data.clip_end = 50.0
cam_obj = bpy.data.objects.new('Showcase4KCam', cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

center = Vector((0.0, 0.0, 0.804))
orbit_radius = 5.0
tilt = math.radians(2.8)

# Load 5.0-second (120 frames @ 24fps) 100,000-strand Warp breeze limit-cycle trajectory
meta = json.loads((WORK / 'hair_breeze_120f_5s_meta.json').read_text(encoding='utf-8'))
sim_frames = meta['n_frames']  # 120 frames = 5.0s exact period -> 2 seamless cycles in 10.0s!
n_points = meta['n_points']
mm_buf = np.memmap(WORK / meta['bin_file'], dtype=np.float16, mode='r', shape=(sim_frames, n_points, 3))

hair_col = bpy.data.collections['04  肩发 · 独立曲线']
obj_by_name = {ob.name: ob for ob in hair_col.objects if ob.type == 'CURVES'}
layer_handles = []
total_curves = 0
for info in meta['layers']:
    obj_name = NPZ_TO_OBJ[info['npz']]
    ob = obj_by_name[obj_name]
    geom = ob.data
    cnt = len(geom.points)
    assert cnt == info['point_count'], f'Mismatch on {obj_name}: {cnt} vs {info["point_count"]}'
    rest_b = np.empty(cnt * 3, dtype=np.float32)
    geom.attributes['position'].data.foreach_get('vector', rest_b)
    rest_b = rest_b.reshape(-1, 3)
    layer_handles.append((ob, geom, rest_b, info['point_offset'], cnt))
    total_curves += len(geom.curves)

assert total_curves == 100000, f'Expected 100000 curves, got {total_curves}'
print(f'[4K60 Showcase] Ready: {total_curves:,} strands | 2160x3840 @ 60fps | {TOTAL_FRAMES} frames | mode={mode}', flush=True)


def set_frame_state(f_idx):
    # 1. Turntable camera angle (seamless 360 deg over 600 frames)
    angle = math.tau * (f_idx / TOTAL_FRAMES)
    cam_obj.location = center + Vector((
        -math.sin(angle) * math.cos(tilt),
        -math.cos(angle) * math.cos(tilt),
        math.sin(tilt),
    )) * orbit_radius
    cam_obj.rotation_euler = (center - cam_obj.location).to_track_quat('-Z', 'Y').to_euler()

    # 2. Smoothly interpolated 100,000-strand Warp breeze (2 exact 5.0s cycles across 600 frames)
    t_sim = ((f_idx % 300) / 300.0) * sim_frames
    i0 = int(math.floor(t_sim)) % sim_frames
    i1 = (i0 + 1) % sim_frames
    alpha = float(t_sim - math.floor(t_sim))
    # Smooth cubic Hermite blend factor for C1 smoothness between 24Hz physics samples at 60Hz output
    s_alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    f0 = mm_buf[i0]
    f1 = mm_buf[i1]
    for ob, geom, rest_b, off, cnt in layer_handles:
        d_mm = f0[off:off + cnt].astype(np.float32) * (1.0 - s_alpha) + f1[off:off + cnt].astype(np.float32) * s_alpha
        d_b = np.empty_like(rest_b)
        d_b[:, 0] = d_mm[:, 0] * 0.001
        d_b[:, 1] = -d_mm[:, 2] * 0.001
        d_b[:, 2] = d_mm[:, 1] * 0.001
        cur = rest_b + d_b
        geom.attributes['position'].data.foreach_set('vector', cur.ravel())
        geom.update_tag()
        ob.update_tag(refresh={'DATA'})
    bpy.context.view_layer.update()


if mode == 'preview':
    for f_idx in (0, 300):
        set_frame_state(f_idx)
        r.filepath = str(WORK / f'preview_4k60_v2_f{f_idx:04d}.png')
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        print(f'[4K60 Preview v2] frame {f_idx:04d} ({f_idx*360//TOTAL_FRAMES} deg) done in {time.time()-t0:.2f}s', flush=True)
elif mode == 'chunk':
    t_all = time.time()
    rendered_now = 0
    for f_idx in range(start_f, min(end_f, TOTAL_FRAMES)):
        out_png = FRAME_DIR / f'frame_{f_idx:04d}.png'
        if out_png.exists() and out_png.stat().st_size > 100000:
            continue
        set_frame_state(f_idx)
        r.filepath = str(out_png)
        t_f = time.time()
        bpy.ops.render.render(write_still=True)
        rendered_now += 1
        print(f'[4K60 Chunk] frame {f_idx:04d}/{TOTAL_FRAMES-1} | {time.time()-t_f:.2f}s', flush=True)
    print(f'[4K60 Chunk] DONE {start_f}..{end_f} ({rendered_now} rendered in {time.time()-t_all:.1f}s)', flush=True)
else:
    t_all = time.time()
    rendered_now = 0
    for f_idx in range(TOTAL_FRAMES):
        out_png = FRAME_DIR / f'frame_{f_idx:04d}.png'
        if out_png.exists() and out_png.stat().st_size > 100000:
            continue
        set_frame_state(f_idx)
        r.filepath = str(out_png)
        t_f = time.time()
        bpy.ops.render.render(write_still=True)
        rendered_now += 1
        if f_idx % 20 == 0 or f_idx == TOTAL_FRAMES - 1:
            elapsed = time.time() - t_all
            rate = elapsed / max(1, rendered_now)
            eta_min = rate * (TOTAL_FRAMES - 1 - f_idx) / 60.0
            print(f'[4K60] frame {f_idx:04d}/{TOTAL_FRAMES-1} | {time.time()-t_f:.2f}s/f | avg={rate:.2f}s/f | ETA={eta_min:.1f}min', flush=True)

    # Save 5 verification snapshots before deleting raw PNG sequence
    for fv in (0, 150, 300, 450, 599):
        shutil.copy2(FRAME_DIR / f'frame_{fv:04d}.png', WORK / f'verify_4k60_f{fv:04d}.png')

    # Encode 4K 60fps MP4 (H.264 High Profile, CRF 16, yuv420p, faststart)
    out_mp4 = OUT / '陈同学 · 4K60帧360度微风精修展示.mp4'
    ffmpeg = shutil.which('ffmpeg') or 'ffmpeg'
    cmd = [
        ffmpeg, '-y',
        '-framerate', str(FPS),
        '-i', str(FRAME_DIR / 'frame_%04d.png'),
        '-c:v', 'libx264',
        '-profile:v', 'high',
        '-level:v', '5.2',
        '-pix_fmt', 'yuv420p',
        '-crf', '16',
        '-movflags', '+faststart',
        str(out_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f'ffmpeg failed: {res.stderr}')
    print(f'[4K60 Showcase] ENCODED {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB) in {(time.time()-t_all)/60:.1f} min', flush=True)

    # Clean up bulky temp frame PNGs and 5s Warp bin cache
    shutil.rmtree(FRAME_DIR, ignore_errors=True)
    del mm_buf
    try:
        (WORK / meta['bin_file']).unlink(missing_ok=True)
    except OSError:
        pass
    print('[4K60 Showcase] CLEANED TEMP FILES AND FINISHED', flush=True)
