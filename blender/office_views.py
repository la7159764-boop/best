"""Cycles 360掳 directional radiance at 16 positions on the tabletop rim."""
import bpy
from math import pi,cos,sin
from pathlib import Path
root=Path(__file__).resolve().parents[1]
tmp=root/'artifacts/office'
bpy.ops.wm.open_mainfile(filepath=str(tmp/'office.blend'),load_ui=False)
s=bpy.context.scene
cam=s.camera
cam.data.type='PANO'
cam.data.panorama_type='EQUIRECTANGULAR'
cam.rotation_euler=(pi/2,0,0)
s.render.use_persistent_data=True
prefs=bpy.context.preferences.addons['cycles'].preferences
# A scene saved on a GPU workstation can be reopened on a CPU-only host.
s.cycles.device='CPU'
for backend in ('OPTIX', 'CUDA'):
    try:
        prefs.compute_device_type=backend
        prefs.refresh_devices()
    except (TypeError, ValueError, RuntimeError):
        continue
    if any(d.type==backend for d in prefs.devices):
        for d in prefs.devices:
            d.use=d.type==backend
        s.cycles.device='GPU'
        break
print('Cycles device:', backend if s.cycles.device=='GPU' else 'CPU', flush=True)
bpy.ops.mesh.primitive_plane_add(size=2,location=(0,33,2.5),rotation=(pi/2,0,0))
card=bpy.context.object
card.scale=(21,10.5,1)
card.visible_shadow=card.visible_diffuse=card.visible_glossy=False
m=bpy.data.materials.new('Campus')
m.use_nodes=True
card.data.materials.append(m)
nodes=m.node_tree.nodes
tex=nodes.new('ShaderNodeTexImage')
tex.image=bpy.data.images.load(str(root/'src/assets/seminar/hunnan.png'))
emit=nodes.new('ShaderNodeEmission')
m.node_tree.links.new(tex.outputs[0],emit.inputs[0])
m.node_tree.links.new(emit.outputs[0],nodes.get('Material Output').inputs[0])
for mode in ('day','night'):
    dark=mode=='night'
    bpy.data.lights['Window'].energy=24 if dark else 218
    bpy.data.lights['Overhead'].energy=32 if dark else 78
    bpy.data.lights['Sun'].energy=0 if dark else 6.5
    s.world.color=(.014,.028,.073) if dark else (.11,.18,.31)
    s.view_settings.exposure=-1.49 if dark else -.63
    emit.inputs['Strength'].default_value=.18 if dark else 2.2
    for i in range(-1,16):
        center=i<0
        angle=i*pi/8
        cam.location=(0,0,1.12) if center else (.69*cos(angle),-.69*sin(angle),.79)
        s.cycles.samples=20 if center else 6
        s.render.resolution_x=1024 if center else 256
        s.render.resolution_y=s.render.resolution_x//2
        label='probe' if center else f'view-{i:02d}'
        s.render.filepath=str(tmp/f'{mode}-{label}.png')
        bpy.ops.render.render(write_still=True)
