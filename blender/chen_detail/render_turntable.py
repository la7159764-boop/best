"""Render a seamless 360-degree full-body turntable from the saved refined Chen blend file."""
from pathlib import Path
import bpy, math, sys, time
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'deliverables' / '陈同学精修'
FRAMES_DIR = ROOT / 'artifacts' / 'chen-detail' / 'turntable_frames'
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
total_frames = int(args[0]) if args else 120
samples = int(args[1]) if len(args) > 1 else 24

scene = bpy.context.scene
r = scene.render
r.engine = 'CYCLES'
r.resolution_x = 1080
r.resolution_y = 1920
r.resolution_percentage = 100
r.image_settings.file_format = 'PNG'
r.image_settings.color_mode = 'RGB'
r.use_persistent_data = True

scene.cycles.samples = samples
scene.cycles.use_denoising = True
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.028
scene.cycles.max_bounces = 5
scene.cycles.transmission_bounces = 4
scene.cycles.transparent_max_bounces = 16

prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'OPTIX'
prefs.refresh_devices()
if any(d.type == 'OPTIX' for d in prefs.devices):
    for dev in prefs.devices:
        dev.use = dev.type == 'OPTIX'
    scene.cycles.device = 'GPU'

# Hide the single-sided L-shaped backdrop wall so rear 180-deg frames are never occluded,
# and add a clean 360-degree radial shadow-catcher floor matching the studio backdrop seamlessly.
backdrop = bpy.data.objects.get('无缝影棚')
if backdrop is not None:
    backdrop.hide_render = True
    backdrop.hide_viewport = True

bpy.ops.mesh.primitive_circle_add(vertices=96, radius=14.0, fill_type='NGON', location=(0.0, 0.0, 0.0))
floor = bpy.context.active_object
floor.name = '360影棚柔光地板'
floor.is_shadow_catcher = True

# Add gentle rear fill light so the back of hair and shirt are evenly illuminated throughout the 360 orbit.
fill_d = bpy.data.lights.new('360背面柔光', 'AREA')
fill_d.energy = 68.0
fill_d.color = (1.0, 0.99, 0.98)
fill_d.shape = 'RECTANGLE'
fill_d.size = 2.4
fill_d.size_y = 2.4
fill_obj = bpy.data.objects.new('360背面柔光', fill_d)
scene.collection.objects.link(fill_obj)
fill_obj.location = (0.2, 2.8, 1.95)
fill_obj.rotation_euler = (Vector((0.0, 0.0, 1.15)) - fill_obj.location).to_track_quat('-Z', 'Y').to_euler()

# Create a dedicated turntable camera preserving full head-to-sole margins at every angle.
cam_data = bpy.data.cameras.new('TurntableCam')
cam_data.type = 'ORTHO'
cam_data.ortho_scale = 1.79
cam_data.clip_start = 0.1
cam_data.clip_end = 50.0
cam_obj = bpy.data.objects.new('TurntableCam', cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

center = Vector((0.0, 0.0, 0.805))
radius = 5.0
tilt = math.radians(2.8)

t0 = time.time()
for i in range(total_frames):
    angle = math.tau * (i / total_frames)
    cam_obj.location = center + Vector((
        -math.sin(angle) * math.cos(tilt),
        -math.cos(angle) * math.cos(tilt),
        math.sin(tilt),
    )) * radius
    cam_obj.rotation_euler = (center - cam_obj.location).to_track_quat('-Z', 'Y').to_euler()
    r.filepath = str(FRAMES_DIR / f'frame_{i:04d}.png')
    bpy.ops.render.render(write_still=True)
    if (i + 1) % 30 == 0 or i == 0 or i == total_frames - 1:
        elapsed = time.time() - t0
        rate = elapsed / (i + 1)
        print(f'Turntable {i+1}/{total_frames} ({elapsed:.1f}s, {rate:.2f}s/f)', flush=True)

print(f'TURNTABLE_FRAMES_DONE {total_frames} in {time.time() - t0:.1f}s', flush=True)
