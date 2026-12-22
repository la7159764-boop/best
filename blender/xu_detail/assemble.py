"""Assemble Xu (06 · 许同学, stu-paper-start, male 1.732 m) photorealistic 3D model in Blender 5.3.
Includes Google GNM v4 quad head (17,662 quads), thin silver soft-rectangular wire-frame glasses,
100,000 independent soft 5:5 curtain-parted male short hair curves, NVIDIA Warp GPU-draped slate-blue V-neck
knit sweater vest + crisp white Oxford long-sleeve button-down shirt + draped dark charcoal straight dress
trousers, masculine sculpted hands (10 nails), and navy/white retro campus running sneakers."""
import sys, os, time, json, math
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from surface import *

args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
ver = args[0] if args else '01'
final = 'final' in args
scene = bpy.context.scene
r = scene.render
r.engine = 'CYCLES'
scene.cycles.samples = 64 if final else 12
scene.cycles.use_denoising = True
scene.cycles.denoising_use_gpu = False
scene.cycles.use_auto_tile = False
scene.cycles.max_bounces = 5
scene.cycles.transmission_bounces = 4
scene.cycles.transparent_max_bounces = 16
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = .016 if final else .038
scene.cycles.seed = 6801
r.hair_type = 'STRAND'
r.hair_subdiv = 1
r.use_persistent_data = True
r.image_settings.file_format = 'PNG'
r.image_settings.color_mode = 'RGB'
r.resolution_percentage = 100
r.film_transparent = False
scene.view_settings.view_transform = 'Standard'
scene.view_settings.exposure = -.405
bpy.context.preferences.filepaths.save_version = 0

for ob in list(scene.objects):
    if ob.name in ('Cube', 'Light', 'Camera') or ob.name.startswith(('Head.', 'Glasses.', 'Hair.', 'Jewelry.', 'Apparel.', 'Sleeve.', 'Seams.', 'Trousers.', 'Hand.', 'Shoe.', 'Ankle.', 'Stitch.')):
        bpy.data.objects.remove(ob, do_unlink=True)
for im in list(bpy.data.images):
    if im.name.startswith(('许同学', 'face', 'stu-')):
        bpy.data.images.remove(im, do_unlink=True)
for col in list(bpy.data.collections):
    if not col.objects and not col.children:
        bpy.data.collections.remove(col)

data = dict(np.load(W / 'model.npz'))
tex = bpy.data.images.load(str(HERE / 'diffuse_reference.png'))
tex.pack()
tex.filepath = '//maps/face.png'
v, q, uv, tags = data['v'], data['q'], data['uv'], data['tags']

mats = [
    skin(tex),
    skin(tex, True),
    material('03 / 口腔', [.265, .075, .072], .44),
    material('04 / 牙龈与舌', [.555, .218, .186], .35, sub=.18, scale=.00075),
    material('05 / 牙釉质', [.872, .832, .774], .20, sub=.24, scale=.0015, coat=.14),
    iris(),
    corneal_surface(),
    material('08 / 眼睑内侧', [.468, .18, .136], .32, sub=.205, scale=.00038),
]


def part(name, sel, sub):
    ids, inds = np.unique(q[sel], return_inverse=True)
    m = mesh(name, v[ids], inds.reshape(-1, 4), mats, '01  GNM · 头部与眼口', sub).data
    m.polygons.foreach_set('material_index', tags[sel].astype('i4'))
    point_color(m, 'Tissue', data['pigment'][ids])
    point_color(m, 'Weight', data['mask'][ids])
    uvmap(m, 'Face', uv[ids])
    uvmap(m, 'Eye', data['eyeuv'][ids])
    m.uv_layers.active_index = 0
    return m


part('GNM · 颅面与颈部', data['skin'], 2)
part('GNM · 虹膜与巩膜', tags == 5, 2)
part('GNM · 湿润角膜', tags == 6, 2)
part('GNM · 牙弓及牙龈', np.isin(tags, [3, 4]), 1)

import optical
optical.build(data)
import tailor
tailor.build()
import finishing
finishing.build()
if 'hair' in args or final:
    import groom
    groom.build(data, final or 'dense' in args)

sys.path.insert(0, str(HERE.parent))
from common_rig import build_blender_collision_volumes, apply_dramatic_studio_lighting
XU_GLASSES = dict(eye_y=1587.2, cx=5.0, z_lens=137.4, lens_rx=27.2, lens_ry=19.8, lens_dx=34.4, temple_x=75.5)
build_blender_collision_volumes(data, W / 'cloth_sim_result.npz', mesh, grid, group, material, glasses_cfg=XU_GLASSES)
apply_dramatic_studio_lighting(scene, group, eye_z=1.592)


def focus(light, aim):
    light.rotation_euler = (Vector(aim) - light.location).to_track_quat('-Z', 'Y').to_euler()


def device():
    prefs = bpy.context.preferences.addons['cycles'].preferences
    try:
        prefs.compute_device_type = 'OPTIX'; prefs.refresh_devices()
        if any(d.type == 'OPTIX' for d in prefs.devices):
            for d in prefs.devices: d.use = d.type == 'OPTIX'
            scene.cycles.device = 'GPU'
    except RuntimeError:
        scene.cycles.device = 'CPU'


def camera(name, angle, tilt, center, span, width, height):
    cam = bpy.data.objects.get(name)
    if cam is None:
        cm = bpy.data.cameras.new(name); cam = bpy.data.objects.new(name, cm)
        group('摄影棚').objects.link(cam)
    a = math.radians(angle); e = math.radians(tilt)
    cam.location = Vector(center) + Vector((-math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * 5
    cam.data.type = 'ORTHO'; cam.data.ortho_scale = span; cam.data.clip_start = 0.1
    focus(cam, center)
    scene.camera = cam
    r.resolution_x = width; r.resolution_y = height
    return cam


views = {
    'front':   ('07 · 正面检视',   0.,   1.0, (.005, -.03, 1.548), .54,  1610, 1920),
    'face':    ('08 · 人像',     -12.,   1.8, (.005, -.03, 1.538), .58,  1800, 2160),
    'back':    ('09 · 后脑短发', 180.,   3.0, (.006,  .01, 1.548), .54,  1680, 2000),
    'rear':    ('10 · 后脑侧后', 134.,   4.0, (.006,  .00, 1.544), .55,  1620, 1890),
    'side':    ('11 · 侧面',      77.,   1.8, (.006, -.01, 1.548), .54,  1680, 1920),
    'body':    ('12 · 全身展示',   3.,   3.0, (0.,    0.,  0.875), 1.94, 1512, 2800),
    'eye':     ('13 · 眼镜与皮肤', -6.,  1.0, (.005, -.09, 1.576), .225, 1930, 1550),
    'crown':   ('14 · 发顶中分',-143.,  52., (.006,  .02, 1.645), .38,  1640, 1580),
    'cloth':   ('15 · 马甲与白衬衫',-18.,5.0, (.004, -.03, 1.170), .76,  1500, 1840),
    'profile': ('16 · 侧颜',     -58.,   3.5, (.006, -.02, 1.558), .52,  1660, 1920),
    'hand':    ('17 · 袖口与手', -12.,   3.0, (.222, -.01, 0.795), .32,  1480, 1800),
    'shoes':   ('18 · 复古慢跑鞋', 39., 17.0, (0.,  -.060, 0.095), .50,  1900, 1350),
    'hand2':   ('19 · 手背细节', -64.,   4.0, (.246, -.02, 0.802), .295, 1290, 1650),
    'slacks':  ('20 · 深灰西裤',  22.,   6.0, (0.,   0.,  0.545), .95,  1460, 1900),
    'nape':    ('21 · 后颈发际', -179.,  2.0, (.006,  .09, 1.535), .44,  1720, 1870),
}
for tpl in views.values():
    camera(*tpl)


def render(key):
    name = views[key][0]
    camera(*views[key])
    if final:
        r.resolution_percentage = 100
        scene.cycles.samples = 64 if key in ('face', 'back', 'eye', 'rear', 'crown', 'nape') else 48
    elif 'hd' in args:
        r.resolution_percentage = 60
    else:
        r.resolution_percentage = 38
    r.filepath = str(OUT / (name + '.png') if final else W / (ver + '_' + key + '.png'))
    print('RENDER', key, scene.cycles.device, r.resolution_percentage, flush=True)
    bpy.ops.render.render(write_still=True)


if final:
    camera(*views['face']); scene.cycles.device = 'CPU'; r.use_persistent_data = False
    r.filepath = '//许同学精修复渲.png'
    scene['GNM'] = 'Google GNM v4 3D head • fitted from stu-paper-start portrait with GLR 729 landmarks.'
    scene['版本'] = '许同学 · 写实精修 06 · 10万男士中分短发与NVIDIA Warp力学模拟'
    scene['目标身高'] = '1.732 m'
    scene.name = '许同学 · Xu • GNM v4'
    for c in list(bpy.data.collections):
        if not c.objects and not c.children:
            bpy.data.collections.remove(c)
    bpy.data.orphans_purge(do_recursive=True)
    OUT.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / '许同学 · 发丝与材质精修.blend'), compress=True)
    r.use_persistent_data = True

device()
for k in args[1:]:
    if k in views:
        render(k)
print('XU_FINISHED', ver, flush=True)
