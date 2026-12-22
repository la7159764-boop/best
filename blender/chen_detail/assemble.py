"""Build a new photographic portrait in the standing Chen Blender project."""
import sys,os,time,json,math,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from surface import *
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
ver=args[0] if args else '01'
final='final' in args
scene=bpy.context.scene
assert scene.name=='stu-cross-ai'
r=scene.render
r.engine='CYCLES'
scene.cycles.samples=64 if final else 9
scene.cycles.use_denoising=True;scene.cycles.denoising_use_gpu=False;scene.cycles.use_auto_tile=False;scene.cycles.max_bounces=5;scene.cycles.transmission_bounces=4;scene.cycles.transparent_max_bounces=16
scene.cycles.use_adaptive_sampling=True
scene.cycles.adaptive_threshold=.014 if final else .041
scene.cycles.seed=1601
r.hair_type='STRAND'
r.hair_subdiv=1
r.use_persistent_data=True
r.image_settings.file_format='PNG';r.image_settings.color_mode='RGB';r.resolution_percentage=100
r.film_transparent=False
scene.view_settings.view_transform='Standard'
scene.view_settings.exposure=-.405
bpy.context.preferences.filepaths.save_version=0
# Operate only on a new, non-interactive copy. No previous project is saved or modified.
for ob in list(scene.objects):
    if ob.name.startswith(('Head.','Glasses.','Hair.','Jewelry.')):bpy.data.objects.remove(ob,do_unlink=True)
for im in list(bpy.data.images):
    if im.name.startswith(('陈同学','face •')):bpy.data.images.remove(im,do_unlink=True)
for col in list(bpy.data.collections):
    if not col.objects and not col.children:bpy.data.collections.remove(col)
data=dict(np.load(W/'model.npz'))
tex=bpy.data.images.load(str(HERE/'diffuse_reference.png'));tex.pack()
tex.filepath='//maps/face.png'
v,q,uv,tags=data['v'],data['q'],data['uv'],data['tags']
# Build GNM as separate anatomical components retaining quad topology.
mats=[skin(tex),skin(tex,True),material('03 / 口腔',[.265,.075,.072],.44),
      material('04 / 牙龈与舌',[.555,.218,.186],.35,sub=.18,scale=.00075),
      material('05 / 牙釉质',[.862,.818,.754],.21,sub=.24,scale=.0015,coat=.14),
      iris(),corneal_surface(),
      material('08 / 眼睑内侧',[.468,.18,.136],.32,sub=.205,scale=.00038)]
def part(name,sel,sub):
    ids,inds=np.unique(q[sel],return_inverse=True)
    m=mesh(name,v[ids],inds.reshape(-1,4),mats,'01  GNM · 头部与眼口',sub).data
    m.polygons.foreach_set('material_index',tags[sel].astype('i4'))
    point_color(m,'Tissue',data['pigment'][ids]);point_color(m,'Weight',data['mask'][ids])
    uvmap(m,'Face',uv[ids]);uvmap(m,'Eye',data['eyeuv'][ids])
    m.uv_layers.active_index=0
    return m
part('GNM · 颅面与颈部',data['skin'],2)
part('GNM · 虹膜与巩膜',tags==5,2)
part('GNM · 湿润角膜',tags==6,2)
part('GNM · 牙弓及牙龈',np.isin(tags,[3,4]),1)
if (HERE/'optical.py').exists():
    import optical
    optical.build(data)
if (HERE/'tailor.py').exists():
    import tailor
    tailor.build()
if (HERE/'finishing.py').exists():
    import finishing
    finishing.build()
if 'hair' in args or final:
    import groom
    groom.build(data,final or 'dense' in args)
# Studio setup.
def focus(light,aim):
    light.rotation_euler=(Vector(aim)-light.location).to_track_quat('-Z','Y').to_euler()
# Multi-layer warm/cool editorial studio lighting for rich fold sculpting, rim highlights and unified garment/shoe specular response without highlight clipping.
for light in [o for o in scene.objects if o.type=='LIGHT']:
    if light.name=='柔光主灯':
        light.location=(-1.72,-1.95,2.48);light.data.energy=92;light.data.size=1.42;light.data.color=(1.,.955,.895)
    elif light.name=='正面补光':
        light.location=(1.85,-2.55,1.72);light.data.energy=32;light.data.size=2.30;light.data.color=(.84,.92,1.)
    else:
        light.location=(1.42,1.25,2.38);light.data.energy=56;light.data.size=1.22;light.data.color=(1.,.93,.83)
    focus(light,(0,0,1.18))
def area(name,pos,aim,power,col,width,height):
    d=bpy.data.lights.new(name,'AREA');d.energy=power;d.color=col;d.shape='RECTANGLE'
    d.size=width;d.size_y=height
    obj=bpy.data.objects.new(name,d);group('摄影棚').objects.link(obj);obj.location=pos
    focus(obj,aim)
    return obj
sys.path.insert(0, str(HERE.parent))
from common_rig import build_blender_collision_volumes, apply_dramatic_studio_lighting
build_blender_collision_volumes(
    data, W / 'cloth_sim_result.npz', mesh, grid, group, material,
    glasses_cfg=dict(eye_y=1475.0, cx=5.8, z_lens=134.6, lens_rx=27.5, lens_ry=22.5, lens_dx=33.0),
)
apply_dramatic_studio_lighting(scene, group, eye_z=1.475)
for scr in bpy.data.screens:
    for a in scr.areas:
        if a.type=='VIEW_3D':
            sp=a.spaces.active;sp.overlay.show_overlays=False;sp.shading.type='SOLID';sp.shading.color_type='MATERIAL'
            sp.region_3d.view_perspective='CAMERA'
def device():
    prefs=bpy.context.preferences.addons['cycles'].preferences
    try:
        prefs.compute_device_type='OPTIX';prefs.refresh_devices()
        if any(d.type=='OPTIX' for d in prefs.devices):
            for d in prefs.devices:d.use=d.type=='OPTIX'
            scene.cycles.device='GPU'
    except RuntimeError:scene.cycles.device='CPU'
def camera(name,angle,tilt,center,span,width,height):
    cam=bpy.data.objects.get(name)
    if cam is None:
        cm=bpy.data.cameras.new(name);cam=bpy.data.objects.new(name,cm)
        group('摄影棚').objects.link(cam)
    a=math.radians(angle);e=math.radians(tilt)
    cam.location=Vector(center)+Vector((-math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e)))*5
    cam.data.type='ORTHO';cam.data.ortho_scale=span;cam.data.clip_start=4.54 if name[:2]!='12' else .1
    focus(cam,center)
    scene.camera=cam
    r.resolution_x=width;r.resolution_y=height
    return cam
views={
    'front':('07 · 正面检视',0.,.9,(.004,-.043,1.413),.495,1610,1920),
    'face':('08 · 人像',-12,1.89,(.005,-.037,1.399),.533,1800,2160),
    'back':('09 · 后脑发丝',180,3.2,(.009,.01,1.413),.501,1680,2000),
    'rear':('10 · 发尾',134,4,(.006,0.,1.411),.513,1620,1890),
    'side':('11 · 侧面',77,1.78,(.008,-.018,1.423),.504,1680,1920),
    'body':('12 · 全身展示',4,3.1,(0.,0.,.802),1.783,1512,2800),
    'eye':('13 · 眼镜与皮肤',-6,1,(.006,-.099,1.458),.205,1930,1550),
    'crown':('14 · 发顶',-143,53,(.007,0.,1.529),.329,1640,1580),
    'cloth':('15 · 服装',-18,5,(.003,-.029,1.058),.664,1500,1840),
    'profile':('16 · 侧颜',-58,3.5,(.008,-.032,1.43),.465,1660,1920),
    'hand':('17 · 袖口与手',-12,3,(.182,-.011,.727),.291,1480,1800),
    'shoes':('18 · 鞋履',39,17,(0,-.054,.084),.441,1900,1350)}
views.update({'hand2':('19 · 手背细节',-64,4,(.204,-.021,.736),.267,1290,1650),
              'slacks':('20 · 裤装细节',14,6,(0.,0.,.506),.861,1460,1900),
              'nape':('21 · 后发特写',-179.7,1.,(.008,.094,1.376),.385,1720,1870)})
for tpl in views.values():camera(*tpl)
def render(key):
    name=views[key][0];camera(*views[key])
    if final:
        r.resolution_percentage=100
        scene.cycles.samples=64 if key in ('face','back','eye','rear','crown') else 48
    elif 'hd' in args:r.resolution_percentage=64
    else:r.resolution_percentage=39
    r.filepath=str(OUT/(name+'.png') if final else W/(ver+'_'+key+'.png'))
    print('RENDER',key,scene.cycles.device,r.resolution_percentage,flush=True)
    try:bpy.ops.render.render(write_still=True)
    except RuntimeError:
        scene.cycles.device='CPU';bpy.ops.render.render(write_still=True)
if final:
    camera(*views['face']);scene.cycles.device='CPU';r.use_persistent_data=False
    r.filepath='//陈同学精修复渲.png'
    scene['GNM']='Google GNM v4 3D head • fitted from the original Chen portrait with GLR 729 landmarks, 603 used.'
    scene['说明']='头发为 Cycles 曲线发丝。使用 F12 查看完整效果。实心预览不显示皮肤和布料纹理。'
    scene['版本']='陈同学 · 写实精修 04 · 10万发丝与NVIDIA Warp力学模拟'
    # Pack only the new asset graph. The lower body and hair no longer depend on old photo projections.
    for c in list(bpy.data.collections):
        if not c.objects and not c.children:bpy.data.collections.remove(c)
    bpy.data.orphans_purge(do_recursive=True)
    for note,filename in [('Google GNM · Apache 2.0','GNM-LICENSE.txt')]:
        txt=bpy.data.texts.new(note);txt.write((HERE/filename).read_text(encoding='utf-8-sig'))
    scene['目标身高']='1.615 m'
    scene['完整角色']='实尺度站姿。建议使用渲染视图查看皮肤及毛发。'
    scene.name='陈同学 · Chen • GNM v4'
    # Render the same model on an orbit with cameras kept clear of the sweep.

    for a in bpy.data.screens:
        if a.name=='Layout':
            for ar in a.areas:
                if ar.type=='VIEW_3D':ar.spaces.active.region_3d.view_camera_zoom=0.
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'陈同学 · 发丝与材质精修.blend'),compress=True)
    r.use_persistent_data=True
device()
for k in args[1:]:
    if k in views:render(k)
print('FINISHED',ver,flush=True)
