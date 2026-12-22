"""Verify Teacher Lin's saved Blender project (including zero-penetration BVH audit) and render all 15 full-res views."""
from pathlib import Path
import bpy, json, sys, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'deliverables' / '林老师精修'
WORK = ROOT / 'artifacts' / 't01-detail'
scene = bpy.context.scene
r = scene.render
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []

sizes = {
    7: (1610, 1920), 8: (1800, 2160), 9: (1680, 2000), 10: (1620, 1890), 11: (1680, 1920),
    12: (1512, 2800), 13: (1930, 1550), 14: (1640, 1580), 15: (1500, 1840), 16: (1660, 1920),
    17: (1480, 1800), 18: (1900, 1350), 19: (1290, 1650), 20: (1460, 1900), 21: (1720, 1870),
}
cameras = {int(cam.name.split()[0]): cam for cam in scene.objects if cam.type == 'CAMERA' and cam.name[:2].isdigit()}
assert all(n in cameras for n in sizes)

g = bpy.data.collections['04  齐颌波波短发 · 独立曲线']
hair = {}
for ob in g.objects:
    assert ob.type == 'CURVES'
    geom = ob.data
    count = len(geom.curves)
    coords = np.empty(len(geom.points) * 3, 'f4')
    geom.attributes['position'].data.foreach_get('vector', coords)
    p = coords.reshape(count, -1, 3)
    width = np.empty(len(geom.points), 'f4')
    geom.attributes['radius'].data.foreach_get('value', width)
    assert np.isfinite(p).all() and width.min() > 0 and np.all(np.isfinite(width))
    L = np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1)
    hair[ob.name] = dict(curves=count, points=len(geom.points), median_length_mm=round(float(np.median(L) * 1000), 2), diameter_um_max=round(float(width.max() * 2e6), 1))
    assert any(node.bl_idname == 'ShaderNodeBsdfHairPrincipled' for node in geom.materials[0].node_tree.nodes)

assert len(g.objects) == 10
assert sum(len(o.data.curves) for o in g.objects) == 100000
assert len([o for o in scene.objects if o.name.startswith('甲面')]) == 10
assert not any(o.name.startswith(('Head.Face', 'Hair.', 'Apparel.', 'Glasses.')) for o in scene.objects)
parts = [o for o in scene.objects if o.name.startswith('GNM ·')]
assert len(parts) == 4 and sum(len(o.data.polygons) for o in parts) == 17662
im = [v for v in bpy.data.images if v.source == 'FILE' and v.users > 0]
assert im and all(v.packed_file for v in im)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_rig import audit_blend_collisions
col_audit = audit_blend_collisions('04  齐颌波波短发 · 独立曲线', eye_z_m=1.518)

report = dict(
    blender=bpy.app.version_string,
    asset=Path(bpy.data.filepath).name,
    sha256=hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest(),
    curves=hair,
    head_hairs=sum(a['curves'] for a in hair.values()),
    cameras=len(cameras),
    head_part_faces={v.name: len(v.data.polygons) for v in parts},
    packed_images=[v.name for v in im],
    meshes=sum(v.type == 'MESH' for v in scene.objects),
    model='GNM v4 • Edge XXS GLR',
    fit=json.loads((WORK / 'residual.json').read_text()),
    collision_audit=col_audit,
)
(OUT / '工程检查.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print('T01 Scene verified', report['head_hairs'], report['head_part_faces'], report['packed_images'], flush=True)

prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'OPTIX'
prefs.refresh_devices()
if any(d.type == 'OPTIX' for d in prefs.devices):
    for dev in prefs.devices:
        dev.use = dev.type == 'OPTIX'
    scene.cycles.device = 'GPU'
scene.cycles.denoising_use_gpu = False
scene.cycles.use_auto_tile = False
r.use_persistent_data = True

for k in [int(n) for n in args if n.isdigit()]:
    scene.camera = cam = cameras[k]
    r.resolution_x, r.resolution_y = sizes[k]
    r.resolution_percentage = 100
    scene.cycles.samples = 64 if k in [7, 8, 9, 10, 13, 14, 21] else 48
    r.filepath = str(OUT / (cam.name + '.png'))
    print('Rendering T01', k, scene.cycles.device, scene.cycles.samples, cam.name, flush=True)
    bpy.ops.render.render(write_still=True)
print('T01_DETAIL_DONE', flush=True)
