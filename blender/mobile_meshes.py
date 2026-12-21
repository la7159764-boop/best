"""Build lightweight, fully 3D mobile seats from the editable Blender portraits."""
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

SOURCE = Path(__file__).resolve().parent / 'portraits'
OUT = SOURCE.parents[1] / 'public' / 'portraits' / 'mobile'
OUT.mkdir(parents=True, exist_ok=True)


def bake_contact(mesh):
    """Bake only local occlusion. Directional light stays in the room as the table turns."""
    tree = BVHTree.FromPolygons([v.co for v in mesh.vertices], [p.vertices[:] for p in mesh.polygons])
    pigment = mesh.color_attributes['Pigment'].data
    rays = []
    for i in range(16):
        r = math.sqrt((i + .5) / 16)
        angle = i * 2.399963
        rays.append(Vector((math.cos(angle)*r, math.sin(angle)*r, math.sqrt(1 - r*r))))
    for v in mesh.vertices:
        normal = v.normal
        basis = normal.to_track_quat('Z', 'Y')
        start = v.co + normal * .001
        occlusion = 0.
        for ray in rays:
            d = tree.ray_cast(start, basis @ ray, .055)[3]
            if d is not None:
                occlusion += 1 - d / .055
        red, green, blue, alpha = pigment[v.index].color
        factor = 1 - .52 * occlusion / len(rays)
        pigment[v.index].color = (red*factor, green*factor, blue*factor, alpha)


def export(key):
    bpy.ops.wm.open_mainfile(filepath=str(SOURCE / f'{key}.blend'), load_ui=False)
    arm = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
    arm.rotation_euler.z = 0
    body = next(o for o in arm.children if o.type == 'MESH')
    bpy.ops.object.select_all(action='DESELECT')
    arm.select_set(True)
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    decimation = body.modifiers.new('Phone mesh', 'DECIMATE')
    decimation.ratio = min(1., 24000 / len(body.data.loop_triangles))
    decimation.use_collapse_triangulate = True
    bpy.ops.object.modifier_move_to_index(modifier=decimation.name, index=0)
    bpy.ops.object.modifier_apply(modifier=decimation.name)
    bake_contact(body.data)
    bpy.ops.export_scene.gltf(
        filepath=str(OUT / f'{key}.glb'), export_format='GLB', use_selection=True,
        export_vertex_color='ACTIVE', export_skins=True, export_animations=False,
        export_draco_mesh_compression_enable=True, export_draco_mesh_compression_level=6,
        export_draco_position_quantization=14, export_draco_normal_quantization=10)
    print('MOBILE', key, len(body.data.loop_triangles), flush=True)


if __name__ == '__main__':
    keys = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    for key in keys or sorted(p.stem for p in SOURCE.glob('*.blend')):
        export(key)
