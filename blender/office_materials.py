"""Cycles surface recipes, with packed CC0 textures from material_sources.py."""
import bpy
from pathlib import Path
from math import pi
src = Path(__file__).resolve().parents[1]/'artifacts/materials'

def surface(m, roughness, *, metal=0, coat=0, sheen=0, scale=145, relief=.00035,
            scan=None, repeat=1., strength=.36, leaf=False, skin=False):
    nodes, links=m.node_tree.nodes,m.node_tree.links
    p=nodes.get('Principled BSDF')
    p.inputs['Roughness'].default_value=roughness
    p.inputs['Metallic'].default_value=metal
    p.inputs['Coat Weight'].default_value=coat
    p.inputs['Coat Roughness'].default_value=.23
    p.inputs['Sheen Weight'].default_value=sheen
    if metal: p.inputs['Anisotropic'].default_value=.51
    if skin:
        p.inputs['Subsurface Weight'].default_value=.23
        p.inputs['Subsurface Scale'].default_value=.0016
        p.inputs['Subsurface Radius'].default_value=(1,.43,.23)
    coord=nodes.new('ShaderNodeNewGeometry')
    mapping=nodes.new('ShaderNodeVectorMath')
    mapping.operation='MULTIPLY'
    mapping.inputs[1].default_value=(repeat,repeat,repeat)
    links.new(coord.outputs['Position'],mapping.inputs[0])
    noise=nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value=scale
    noise.inputs['Detail'].default_value=3.
    links.new(mapping.outputs[0],noise.inputs['Vector'])
    height=noise.outputs[0]
    value=height
    if scan:
        im=nodes.new('ShaderNodeTexImage')
        im.image=bpy.data.images.load(str(src/(scan+'_Diffuse.jpg')),check_existing=True)
        im.projection='BOX'
        im.projection_blend=.14
        links.new(mapping.outputs[0],im.inputs[0])
        grey=nodes.new('ShaderNodeRGBToBW')
        links.new(im.outputs[0],grey.inputs[0])
        height=value=grey.outputs[0]
    if leaf:
        attr=nodes.new('ShaderNodeAttribute')
        attr.attribute_name='LeafUV'
        split=nodes.new('ShaderNodeSeparateXYZ')
        links.new(attr.outputs['Vector'],split.inputs[0])
        def math(op,a,b):
            n=nodes.new('ShaderNodeMath')
            n.operation=op
            for idx,v in enumerate([a,b]):
                if isinstance(v,(int,float)): n.inputs[idx].default_value=v
                else: links.new(v,n.inputs[idx])
            return n.outputs[0]
        dist=math('ABSOLUTE',split.outputs[0],0.)
        spine=math('MAXIMUM',0.,math('SUBTRACT',1.,math('MULTIPLY',dist,14.)))
        phase=math('SUBTRACT',split.outputs[1],math('MULTIPLY',dist,.117))
        veins=math('POWER',math('ABSOLUTE',math('SINE',math('MULTIPLY',phase,pi*9),0),0),14)
        value=height=math('ADD',math('ADD',spine,math('MULTIPLY',veins,.39)),math('MULTIPLY',value,.46))
    ramp=nodes.new('ShaderNodeValToRGB')
    for i,col in enumerate([max(.14,1-strength),1+strength*1.6]):
        ramp.color_ramp.elements[i].color=tuple(c*col for c in m.diffuse_color[:3])+(1,)
    if scan:
        ramp.color_ramp.elements[0].position=.035
        ramp.color_ramp.elements[1].position=.66
    links.new(value,ramp.inputs[0])
    links.new(ramp.outputs[0],p.inputs['Base Color'])
    bump=nodes.new('ShaderNodeBump')
    bump.inputs['Distance'].default_value=relief
    bump.inputs['Strength'].default_value=.38
    links.new(height,bump.inputs['Height'])
    links.new(bump.outputs[0],p.inputs['Normal'])
    if leaf:
        thin=nodes.new('ShaderNodeBsdfTranslucent')
        links.new(ramp.outputs[0],thin.inputs[0])
        mix=nodes.new('ShaderNodeMixShader')
        mix.inputs[0].default_value=.21
        links.new(p.outputs[0],mix.inputs[1])
        links.new(thin.outputs[0],mix.inputs[2])
        links.new(mix.outputs[0],nodes.get('Material Output').inputs[0])
    return m

def swatches(make):
    # Dynamic meshes use corresponding reduced shaders in the web renderer.
    for name,tone,scan,rough,nap in [('Office wool rug','487376','wool_boucle',.92,.38),
            ('Herringbone suiting','353e4a','poly_wool_herringbone',.73,.30),
            ('Cotton shirt','edf0ee','cotton_jersey',.79,.16),
            ('Clear oak desk','be8a5a','oak_veneer_02',.38,0)]:
        m=surface(make(name,tone),rough,scan=scan,sheen=nap,coat=.25 if nap==0 else 0)
        m.use_fake_user=True
    m=surface(make('Warm skin','dfab93'),.48,skin=True,scale=980,relief=.000085,strength=.07)
    m.use_fake_user=True
    for name,ior in [('Tumbler',1.51),('Window glass',1.52),('Water',1.333)]:
        m=make(name,'fafcff')
        m.use_fake_user=True
        shader=m.node_tree.nodes.get('Principled BSDF')
        shader.inputs['Transmission Weight'].default_value=1.
        shader.inputs['IOR'].default_value=ior
        shader.inputs['Roughness'].default_value=.045
