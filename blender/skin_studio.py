"""Cycles contact portraits for the clothed cast. Opens originals read-only."""
from pathlib import Path
from math import cos, sin, radians
from mathutils import Vector
import bpy, sys, argparse

parser=argparse.ArgumentParser()
parser.add_argument('--width',type=int,default=1120)
parser.add_argument('--samples',type=int,default=48)
parser.add_argument('--out',type=Path,default=Path('deliverables/skin'))
parser.add_argument('--source',type=Path,default=Path('blender/fullbody'))
parser.add_argument('--angle',type=float,default=27)
parser.add_argument('--studio',type=Path,help='Save relightable portrait .blend files instead of stills')
parser.add_argument('--gpu',action='store_true')
parser.add_argument('--ortho',action='store_true')
parser.add_argument('roles',nargs='*')
opts=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
opts.out.mkdir(exist_ok=True,parents=True)
def light(name,pos,focus,power,size,color,shape='DISK'):
    l=bpy.data.lights.new(name,'AREA')
    l.shape=shape
    l.size=size
    l.energy=power
    l.color=color
    o=bpy.data.objects.new(name,l)
    bpy.context.scene.collection.objects.link(o)
    o.location=pos
    o.rotation_euler=(focus-o.location).to_track_quat('-Z','Y').to_euler()
    return o


def setup(role):
    bpy.ops.wm.open_mainfile(filepath=str((opts.source/(role+'.blend')).resolve()),load_ui=False,use_scripts=False)
    sc=bpy.context.scene
    sc.render.engine='CYCLES'
    sc.render.resolution_percentage=100
    sc.render.resolution_x=opts.width
    sc.render.resolution_y=round(opts.width*1.2)
    sc.cycles.samples=opts.samples
    sc.cycles.max_bounces=5
    sc.cycles.diffuse_bounces=2
    sc.cycles.glossy_bounces=2
    sc.cycles.use_denoising=True
    sc.cycles.use_adaptive_sampling=True
    sc.cycles.adaptive_threshold=.018
    if opts.gpu:
        prefs=bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type='OPTIX'
        for device in prefs.get_devices_for_type('OPTIX'):
            device.use=device.type=='OPTIX'
        sc.cycles.device='GPU'
    sc.view_settings.view_transform='AgX'
    sc.view_settings.look='AgX - Medium High Contrast'
    sc.view_settings.exposure=-.25
    sc.render.image_settings.file_format='PNG'
    sc.render.image_settings.color_mode='RGB'
    sc.render.filepath=str((opts.out/(role+'.png')).resolve())
    world=bpy.data.worlds.new('Soft ambient')
    sc.world=world
    world.use_nodes=True
    bg=world.node_tree.nodes['Background']
    bg.inputs[0].default_value=(.30,.36,.44,1)
    bg.inputs[1].default_value=.42
    bones=sc.objects['Anatomy'].data.bones
    z=(bones['eye.L'].head_local.z+bones['eye.R'].head_local.z)/2
    z=sc.objects['HeadPR5'].get('source_eye_height',z)
    target=Vector((0,-.085,z-.025))
    angle=radians(opts.angle)
    to_eye=Vector((sin(angle),-cos(angle),.034)).normalized()
    right=Vector((cos(angle),sin(angle),0))
    up=Vector((0,0,1))
    def pos(x,y,h):
        return target+right*x+to_eye*y+up*h
    camera=bpy.data.cameras.new('Portrait lens')
    cam=bpy.data.objects.new('Studio camera',camera)
    sc.collection.objects.link(cam)
    sc.camera=cam
    camera.lens=94.
    camera.clip_start=.01
    camera.sensor_fit='VERTICAL'
    camera.sensor_height=32.
    camera.type='ORTHO' if opts.ortho else 'PERSP'
    camera.ortho_scale=.372
    cam.location=pos(0,1.23,0)
    cam.rotation_euler=(-to_eye).to_track_quat('-Z','Y').to_euler()
    light('Key',pos(.68,.58,.46),target,20.,.88,(1.,.84,.72))
    light('Fill',pos(-.72,.42,.22),target,7.4,1.15,(.68,.84,1.))
    light('Edge',pos(.40,-.50,.44),target,9.5,.55,(1.,.78,.56))
    light('Sky',pos(-.34,-.32,.58),target,6.2,.72,(.70,.85,1.))
    light('Bounce',pos(.05,.24,-.42),target,1.25,.65,(1.,.72,.58))
    light('Catchlight',pos(-.16,.64,.22),target,.65,.11,(1.,.95,.88))
    # Camera-only radial backdrop. It neither tints the skin nor shadows the model.
    bpy.ops.mesh.primitive_plane_add(size=2,location=pos(0,-1.2,0),rotation=cam.rotation_euler)
    plane=bpy.context.object
    plane.visible_shadow=plane.visible_diffuse=plane.visible_glossy=False
    mat=bpy.data.materials.new('Slate')
    plane.data.materials.append(mat)
    mat.use_nodes=True
    tree=mat.node_tree
    uv=tree.nodes.new('ShaderNodeTexCoord')
    distance=tree.nodes.new('ShaderNodeVectorMath')
    distance.operation='DISTANCE'
    distance.inputs[1].default_value=(.52,.435,0)
    tree.links.new(uv.outputs['UV'],distance.inputs[0])
    gradient=tree.nodes.new('ShaderNodeValToRGB')
    ramp=gradient.color_ramp
    ramp.elements[0].color=(.128,.227,.275,1.)
    ramp.elements[1].position=.37
    ramp.elements[1].color=(.009,.016,.039,1.)
    tree.links.new(distance.outputs['Value'],gradient.inputs[0])
    em=tree.nodes.new('ShaderNodeEmission')
    tree.links.new(gradient.outputs[0],em.inputs[0])
    tree.links.new(em.outputs[0],tree.nodes.get('Material Output').inputs[0])
    if opts.studio:
        opts.studio.mkdir(parents=True,exist_ok=True)
        sc.render.filepath='//'+role+'-portrait.png'
        bpy.context.preferences.filepaths.save_version=0
        bpy.ops.object.select_all(action='DESELECT')
        bpy.context.view_layer.objects.active=sc.objects['HeadPR5']
        for a in bpy.context.screen.areas:
            if a.type=='VIEW_3D':
                a.spaces.active.region_3d.view_perspective='CAMERA'
                a.spaces.active.region_3d.view_camera_zoom=10.
                a.spaces.active.shading.type='MATERIAL'
                a.spaces.active.overlay.show_overlays=False
        bpy.ops.wm.save_as_mainfile(filepath=str((opts.studio/(role+'.blend')).resolve()),compress=True)
    else:
        bpy.ops.render.render(write_still=True)


for role in opts.roles or ['student-f','student-m','teacher-f','teacher-m']:
    setup(role)
