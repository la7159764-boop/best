"""Render the roster thumbnails from the same four textured models as the live stage."""
from pathlib import Path
import json
import math
import sys

import bpy

sys.path.insert(0, str(Path(__file__).parent))
from portraits import studio, PROFILES, mix, OUT, ROOT
from campus_cast import SOURCES, STAGING


def wardrobe(mat, model):
    tree = mat.node_tree
    shader = next(n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED')
    source = shader.inputs["Base Color"].links[0].from_node
    # Keep the face, hair, eyes and hands in their original colours.
    tex = tree.nodes.new('ShaderNodeTexCoord')
    xyz = tree.nodes.new('ShaderNodeSeparateXYZ')
    tree.links.new(tex.outputs['Generated'], xyz.inputs[0])
    mask = tree.nodes.new('ShaderNodeMapRange')
    mask.inputs[1].default_value = .796
    mask.inputs[2].default_value = .83
    mask.inputs[3].default_value = 1.
    mask.inputs[4].default_value = 0.
    tree.links.new(xyz.outputs['Z'], mask.inputs[0])
    tint = tree.nodes.new('ShaderNodeMixRGB')
    tint.blend_type = 'MULTIPLY'
    amount = mask.outputs[0]
    if model == "teacher-m":
        # Use the blue wool only. The white collar and shirt reflect more light.
        rgb = tree.nodes.new('ShaderNodeSeparateColor')
        tree.links.new(source.outputs['Color'], rgb.inputs[0])
        jacket = tree.nodes.new('ShaderNodeMapRange')
        jacket.inputs[1].default_value = .025
        jacket.inputs[2].default_value = .16
        jacket.inputs[3].default_value = 1.
        jacket.inputs[4].default_value = 0.
        tree.links.new(rgb.outputs[0], jacket.inputs[0])
        blend = tree.nodes.new('ShaderNodeMath')
        blend.operation = 'MULTIPLY'
        tree.links.new(amount, blend.inputs[0])
        tree.links.new(jacket.outputs[0], blend.inputs[1])
        amount = blend.outputs[0]
    tree.links.new(amount, tint.inputs[0])
    tree.links.new(source.outputs['Color'], tint.inputs[1])
    tree.links.new(tint.outputs[0], shader.inputs["Base Color"])
    return tint


def render(model, keys):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new('Studio')
    src = next(k for k,v in SOURCES.items() if v == model)
    bpy.ops.import_scene.gltf(filepath=str(STAGING / (src+'.glb')), import_shading='NORMALS')
    rig = next(o for o in scene.objects if o.type=='ARMATURE')
    rig.animation_data_clear()
    rig.data.pose_position = 'REST'
    rig.rotation_mode='XYZ'
    body = next(o for o in rig.children if o.type=='MESH')
    cloth = wardrobe(body.data.materials[0], model)
    gradient = studio(scene)
    for obj in scene.objects:
        if obj.type in ('LIGHT','CAMERA') or obj.name.startswith('Plane'):
            obj.location.z += .595
    scene.camera.data.ortho_scale = .49
    scene.cycles.samples = 14
    scene.cycles.max_bounces = 2
    scene.render.use_persistent_data = True
    for key in keys:
        data = roster[key]
        style = PROFILES[key]
        cloth.inputs[2].default_value = (*data['cloth'],1.)
        gradient[0].color = (*mix('fff6e9', style.trim, .21), 1.)
        gradient[1].color = (*mix('e6efff', style.cloth, .45), 1.)
        rig.rotation_euler.z = math.radians(style.yaw)
        scene.render.filepath = str(OUT/(key+'.webp'))
        bpy.ops.render.render(write_still=True)
        print('CARD', key, model, flush=True)


roster = json.loads((ROOT/'src/services/cast.json').read_text('utf8'))
selected = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else list(roster)
for template in SOURCES.values():
    chosen = [key for key in selected if roster[key]['model']==template]
    if chosen:
        render(template, chosen)
