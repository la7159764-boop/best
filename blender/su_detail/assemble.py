"""Assemble Su (04 · 苏同学, stu-freshman-explore) photorealistic 3D model in Blender 5.3.
Includes Google GNM v4 quad head (17,662 quads), 100,000 independent high-ponytail hair curves + scrunchie,
NVIDIA Warp GPU-draped sage-green zip sweatshirt + white inner crew T-shirt + heather-gray cuffed sweatpants,
sculpted hands with 10 lunula nails, and trendy cream/sage-green retro chunky mesh/suede laced running sneakers."""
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
scene.cycles.seed = 2601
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

# Remove legacy base objects; original aty-real project is never modified.
for ob in list(scene.objects):
    if ob.name in ('Cube', 'Light', 'Camera') or ob.name.startswith(('Head.', 'Glasses.', 'Hair.', 'Jewelry.', 'Apparel.', 'Sleeve.', 'Seams.', 'Trousers.', 'Hand.', 'Shoe.', 'Ankle.', 'Stitch.')):
        bpy.data.objects.remove(ob, do_unlink=True)
for im in list(bpy.data.images):
    if im.name.startswith(('苏同学', 'face', 'stu-')):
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

import eyelashes
eyelashes.build(data)
import tailor
tailor.build()
import finishing
finishing.build()
if 'hair' in args or final:
    import groom
    groom.build(data, final or 'dense' in args)

# Seamless curved studio floor/backdrop sweep matching Chen's editorial studio
if bpy.data.objects.get('无缝影棚') is None:
    bpy.ops.mesh.primitive_circle_add(vertices=96, radius=14.0, fill_type='NGON', location=(0.0, 0.0, 0.0))
    fl = bpy.context.active_object
    fl.name = '无缝影棚'
    fl.is_shadow_catcher = True
    group('摄影棚').objects.link(fl)
    if fl.name in scene.collection.objects:
        scene.collection.objects.unlink(fl)

def focus(light, aim):
    light.rotation_euler = (Vector(aim) - light.location).to_track_quat('-Z', 'Y').to_euler()

for light in [o for o in scene.objects if o.type == 'LIGHT']:
    if light.name == '柔光主灯':
        light.location = (-1.72, -1.95, 2.48); light.data.energy = 92; light.data.size = 1.42; light.data.color = (1., .955, .895)
    elif light.name == '正面补光':
        light.location = (1.85, -2.55, 1.72); light.data.energy = 34; light.data.size = 2.30; light.data.color = (.84, .92, 1.)
    else:
        light.location = (1.42, 1.25, 2.38); light.data.energy = 58; light.data.size = 1.22; light.data.color = (1., .93, .83)
    focus(light, (0, 0, 1.18))

def area(name, pos, aim, power, col, width, height):
    d = bpy.data.lights.new(name, 'AREA'); d.energy = power; d.color = col; d.shape = 'RECTANGLE'
    d.size = width; d.size_y = height
    obj = bpy.data.objects.new(name, d); group('摄影棚').objects.link(obj); obj.location = pos
    focus(obj, aim)
    return obj

sys.path.insert(0, str(HERE.parent))
from common_rig import build_blender_collision_volumes, apply_dramatic_studio_lighting
build_blender_collision_volumes(data, W / 'cloth_sim_result.npz', mesh, grid, group, material, glasses_cfg=None)
apply_dramatic_studio_lighting(scene, group, eye_z=1.496)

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
    'front':   ('07 · 正面检视',   0.,   1.0, (.005, -.03, 1.445), .52,  1610, 1920),
    'face':    ('08 · 人像',     -12.,   1.8, (.005, -.03, 1.435), .56,  1800, 2160),
    'back':    ('09 · 后脑马尾', 180.,   3.0, (.006,  .01, 1.445), .54,  1680, 2000),
    'rear':    ('10 · 马尾侧后', 134.,   4.0, (.006,  .00, 1.440), .55,  1620, 1890),
    'side':    ('11 · 侧面',      77.,   1.8, (.006, -.01, 1.445), .54,  1680, 1920),
    'body':    ('12 · 全身展示',   3.,   3.0, (0.,    0.,  0.820), 1.84, 1512, 2800),
    'eye':     ('13 · 五官与皮肤', -6.,  1.0, (.005, -.09, 1.472), .215, 1930, 1550),
    'crown':   ('14 · 发顶与发圈',-143., 52., (.006,  .02, 1.545), .36,  1640, 1580),
    'cloth':   ('15 · 卫衣与拉链', -18., 5.0, (.004, -.03, 1.075), .68,  1500, 1840),
    'profile': ('16 · 侧颜',     -58.,   3.5, (.006, -.02, 1.455), .50,  1660, 1920),
    'hand':    ('17 · 袖口与手', -12.,   3.0, (.190, -.01, 0.745), .30,  1480, 1800),
    'shoes':   ('18 · 慢跑鞋',    39.,  17.0, (0.,  -.055, 0.088), .46,  1900, 1350),
    'hand2':   ('19 · 手背细节', -64.,   4.0, (.212, -.02, 0.750), .275, 1290, 1650),
    'slacks':  ('20 · 卫裤细节',  14.,   6.0, (0.,    0.,  0.505), .88,  1460, 1900),
    'nape':    ('21 · 马尾特写', -179.,  2.0, (.006,  .09, 1.430), .44,  1720, 1870),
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
    r.filepath = '//苏同学精修复渲.png'
    scene['GNM'] = 'Google GNM v4 3D head • fitted from stu-freshman-explore portrait with GLR 729 landmarks, 603 used.'
    scene['版本'] = '苏同学 · 写实精修 01 · 10万高马尾发丝与NVIDIA Warp力学模拟'
    scene['目标身高'] = '1.628 m'
    scene.name = '苏同学 · Su • GNM v4'
    for c in list(bpy.data.collections):
        if not c.objects and not c.children:
            bpy.data.collections.remove(c)
    bpy.data.orphans_purge(do_recursive=True)
    OUT.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / '苏同学 · 发丝与材质精修.blend'), compress=True)
    r.use_persistent_data = True

device()
for k in args[1:]:
    if k in views:
        render(k)
print('SU_FINISHED', ver, flush=True)
