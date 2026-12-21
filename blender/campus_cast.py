"""Blender 5.3. Run from the project root with --python blender/campus_cast.py -- ZIP_DIRECTORY."""
from pathlib import Path
import sys
import zipfile

import bpy
import numpy as np


SOURCES = {"0d6cdd": "student-f", "152fff": "teacher-f", "1a51d2": "student-m", "263ff6": "teacher-m"}
OUT = Path("public/models").resolve()
STAGING = Path("artifacts/seat").resolve()


def weld(obj):
    # UV boundaries come in as separate vertices. Join them before simplifying
    # to avoid visible pinholes in the hair and across the fabric.
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.remove_doubles(threshold=.00001)
    bpy.ops.object.mode_set(mode='OBJECT')
    obj.data.validate(verbose=True, clean_customdata=False)


# Mouth centre x, lip line, eyes, cheek plane in the unposed source (metres).
LANDMARKS = {
    'teacher-m': (.017, 1.688, 1.758, .055),
    'teacher-f': (.008, 1.691, 1.758, .082),
    'student-m': (.000, 1.668, 1.739, .046),
    'student-f': (.006, 1.681, 1.753, .090),
}


def sculpt_face(body, name):
    # Work on the original scan, before either simplification pass. Normal
    # maps alone cannot change the profile of the lips or the eye sockets.
    vertices = body.data.vertices
    xyz = np.empty(len(vertices)*3, dtype=np.float32)
    vertices.foreach_get('co', xyz)
    xyz = xyz.reshape((-1, 3))
    x0, lip, eye, near = LANDMARKS[name]
    x, y, z = xyz[:,0]-x0, xyz[:,2], -xyz[:,1]
    visible = np.clip((z-near)/.022, 0., 1.)
    def patch(h, v, width, height):
        return np.exp(-((h/width)**2+(v/height)**2))
    orbit = np.abs(x)-.037
    lid = y-eye+.0015*(orbit/.02)**2
    seam = y-lip-.003*(x/.035)**2
    profile = (
        .0024*patch(orbit, lid-.016, .024, .010)   # brow ridge
        -.0016*patch(orbit, lid, .021, .012)
        +.0014*patch(orbit, lid-.006, .018, .003)  # upper lid
        +.0010*patch(orbit, lid+.005, .019, .003)
        +.0019*patch(np.abs(x)-.044, y-eye+.026, .023, .016)
        +.0015*patch(x, y-lip-.043, .009, .025)    # nasal bridge and alae
        +.0010*patch(np.abs(x)-.012, y-lip-.025, .005, .006)
        -.0011*patch(x, y-lip-.015, .004, .008)
        +.0020*patch(np.abs(x)-.007, seam-.004, .013, .004)
        +.0021*patch(x, seam+.005, .017, .004)
        -.0014*patch(x, seam, .026, .0024)
        -.0013*patch(np.abs(x)-.031, seam, .006, .005)
        +.0013*patch(x, y-lip+.026, .019, .012))
    xyz[:,1] -= profile*visible
    vertices.foreach_set('co', xyz.ravel())
    body.data.update()
    # Lower collapse weights on the front of the face. A single mesh and skin
    # remain shared across the cast, with an unchanged total triangle budget.
    weights = body.vertex_groups.new(name="Facial detail")
    importance = visible * np.maximum(
        patch(x, y-eye+.035, .070, .085),
        np.maximum(patch(orbit,lid,.029,.021), patch(x,seam,.038,.022)))
    weights.add(list(range(len(vertices))), 1., 'REPLACE')
    bins = np.clip(np.rint(importance*12),0,12)
    for i in range(1,13):
        indices = np.where(bins == i)[0]
        if indices.size:
            weights.add(indices.tolist(), .16 + .84*(1.-i/12)**2, 'REPLACE')


def simplify(obj, count):
    bpy.context.view_layer.objects.active = obj
    modifier = obj.modifiers.new("Screen resolution", "DECIMATE")
    modifier.ratio = min(1., count / len(obj.data.loop_triangles))
    if count > 50000 and obj.vertex_groups.get("Facial detail"):
        modifier.vertex_group = "Facial detail"
        modifier.vertex_group_factor = 5.
    modifier.use_collapse_triangulate = True
    bpy.ops.object.modifier_move_to_index(modifier=modifier.name, index=0)
    bpy.ops.object.modifier_apply(modifier=modifier.name)
    obj.data.validate(verbose=True, clean_customdata=False)


def surface(obj, name, color_size, normal_size=0):
    original = obj.data.materials[0]
    shader = next(n for n in original.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    source = shader.inputs["Base Color"].links
    color = (source[0].from_node.image if source else
             next(node.image for node in original.node_tree.nodes if node.type == "TEX_IMAGE"))
    normal = next((n for n in original.node_tree.nodes if n.type == 'NORMAL_MAP'), None)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    principled = nodes.get("Principled BSDF")
    principled.inputs["Roughness"].default_value = .68
    principled.inputs["Specular IOR Level"].default_value = .24

    def tex(image, size, kind):
        if image.size[0] > size:
            image.scale(size, size)
        # Blender's importer keeps packed source bytes even after a resize.
        # Load the resized buffer separately so the exporter sees the new dimensions.
        space = image.colorspace_settings.name
        scratch = STAGING / (name + kind + str(size) + ".png")
        image.filepath_raw = str(scratch)
        image.file_format = "PNG"
        image.save()
        node = nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(scratch), check_existing=False)
        node.image.colorspace_settings.name = space
        node.image.name = name + kind
        return node.outputs["Color"]

    links.new(tex(color, color_size, "_color"), principled.inputs["Base Color"])
    if normal and normal_size:
        image = normal.inputs["Color"].links[0].from_node.image
        nm = nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = .55
        links.new(tex(image, normal_size, "_normal"), nm.inputs["Color"])
        links.new(nm.outputs[0], principled.inputs["Normal"])
    obj.data.materials[0] = mat


def export(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(path), use_selection=True, export_format='GLB',
        export_image_format='JPEG', export_image_quality=89, export_jpeg_quality=89,
        export_skins=True, export_rest_position_armature=True,
        export_animations=False, export_influence_nb=4, export_all_influences=False,
        export_draco_mesh_compression_enable=True, export_draco_mesh_compression_level=6,
        export_draco_position_quantization=18, export_draco_normal_quantization=11,
        export_draco_texcoord_quantization=13)
    print("EXPORTED", path.name, path.stat().st_size, flush=True)


def convert(key, folder):
    name = SOURCES[key]
    staging = STAGING / (key + ".glb")
    if folder:
        archive, = Path(folder).glob(key + "*.zip")
        STAGING.mkdir(exist_ok=True, parents=True)
        with zipfile.ZipFile(archive) as src:
            staging.write_bytes(src.read("base_basic_pbr.glb"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # Weld glTF's split UV seams before decimation to keep hair and cloth closed.
    bpy.ops.import_scene.gltf(filepath=str(staging), import_shading='NORMALS', merge_vertices=True)
    rig = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    body = next(o for o in rig.children if o.type == "MESH")
    rig.animation_data_clear()
    rig.data.pose_position = "REST"
    for bone in rig.pose.bones:
        bone.matrix_basis.identity()
    body.name = body.data.name = name
    weld(body)
    if name == "student-m":
        # This scan has eight detached fragments, each smaller than one mm.
        # Keep the connected body before decimation collapses them to double faces.
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_mode(type="VERT")
        bpy.ops.mesh.select_all(action="DESELECT")
        bpy.ops.object.mode_set(mode="OBJECT")
        max(body.data.vertices, key=lambda v: v.co.z).select = True
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_linked(delimit=set())
        bpy.ops.mesh.select_all(action="INVERT")
        bpy.ops.mesh.delete(type="VERT")
        bpy.ops.object.mode_set(mode="OBJECT")
        if len(body.data.vertices) < 499000:
            raise ValueError("Unexpected disconnected source mesh")
    sculpt_face(body, name)
    rig.select_set(True)
    for detail, limit, pixels, normal in [("", 122000, 2048, 1024), ("mobile", 35000, 1024, 0)]:
        simplify(body, limit)
        surface(body, name, pixels, normal)
        print(name, detail, len(body.data.loop_triangles), flush=True)
        export(OUT / detail / (name + ".glb"))


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
    for key in args[1:] or SOURCES:
        convert(key, args[0] if args and args[0] != "-" else None)
