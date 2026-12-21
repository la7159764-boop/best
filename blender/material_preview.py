"""Record the actual Blender Material Preview workspace. Requires a graphical window."""
import bpy
import math
import sys
import traceback
from mathutils import Euler, Vector
from pathlib import Path

ROOT=Path('blender/fullbody').resolve()
KEYS=['student-f','student-m','teacher-f','teacher-m']
sample='--sample' in sys.argv
folder=Path('artifacts/material-review' if sample else 'artifacts/material-movie').resolve()
folder.mkdir(parents=True,exist_ok=True)
frames=240
i=0
stage=0
f=0
previous=None
pi=math.pi


def review_header(self,context):
    # Display Blender's actual live shading selector even in narrow split views.
    layout=self.layout
    layout.prop(context.space_data, 'show_gizmo', text='', icon='GIZMO')
    role=Path(bpy.data.filepath).stem
    index=KEYS.index(role) if role in KEYS else 0
    name=['女学生','男学生','女导师','男导师'][index]
    if context.area.x<100:
        layout.label(text=f'{index+1:02} / 04      {name}     ·     {role}.blend')
    else:
        layout.label(text='面部细节     /     Facial detail',icon='VIEW_CAMERA')
    layout.separator_spacer()
    shading=context.space_data.shading
    layout.label(text=shading.bl_rna.properties['type'].enum_items[shading.type].name)
    layout.prop(shading,'type',expand=True,text='')


bpy.types.VIEW3D_HT_header.draw=review_header
bpy.context.preferences.view.show_tooltips=False


def orient(area,portrait,t):
    s=area.spaces.active
    assert s.shading.type=='MATERIAL'
    region=next(r for r in area.regions if r.type=='WINDOW')
    rv=s.region_3d
    height=[1.64,1.76,1.67,1.79][i]
    angle=t*2*pi
    if portrait:
        z=[1.531,1.643,1.560,1.674][i]-.025
        turn=.78*math.sin(angle)
        tilt=.026+.047*math.sin(2*angle)
        span=.395+.115*math.sin(angle)**2
    else:
        z=height*.5
        turn=angle-.53*math.sin(angle)
        tilt=.03
        span=height*1.16
    rv.view_perspective='ORTHO'
    rv.view_rotation=Euler((pi/2-tilt,0,turn),'XYZ').to_quaternion()
    rv.view_location=Vector((0,-.088 if portrait else -.035,z))
    rv.view_distance=span*s.lens/72*max(1,region.width/region.height)
    area.tag_redraw()


def move(areas,frame):
    t=frame/(frames-1)
    for index,area in enumerate(areas):
        orient(area,index==1,t)
    def bump(center,width):
        x=(t-center)/width
        return .5+.5*math.cos(pi*x) if abs(x)<1 else 0
    values={'Blink':bump(.21,.014)+bump(.72,.013),
            'Smile':.14+.27*bump(.53,.22),'Brow':.06+.24*bump(.36,.13),
            'Round':.38*bump(.84,.045),'Wide':.19*bump(.76,.044),
            'Open':.25*bump(.76,.045)+.22*bump(.84,.048)}
    for key in bpy.data.shape_keys:
        for block in key.key_blocks:
            if block.name in values: block.value=values[block.name]
    bpy.context.view_layer.update()


def tick():
    global stage,i,f,previous
    try:
        if stage==0:
            selected=set(sys.argv[sys.argv.index('--')+1:]).intersection(KEYS) if '--' in sys.argv else set()
            while i<len(KEYS) and selected and KEYS[i] not in selected: i+=1
            if i>=len(KEYS):
                print('All views saved',flush=True)
                bpy.ops.wm.quit_blender()
                return None
            bpy.ops.wm.open_mainfile(filepath=str(ROOT/(KEYS[i]+'.blend')),load_ui=False,use_scripts=False)
            stage=1
            return .45
        window=bpy.context.window_manager.windows[0]
        areas=sorted((a for a in window.screen.areas if a.type=='VIEW_3D'),key=lambda a:a.x)
        with bpy.context.temp_override(window=window,screen=window.screen,area=areas[0]):
            if len(areas)==1:
                bpy.ops.screen.area_split(direction='VERTICAL',factor=.435)
                return .45
            assert len(areas)==2
            if stage==1:
                for a in areas:
                    s=a.spaces.active
                    s.shading.type='MATERIAL'
                    s.shading.studio_light='city.exr'
                    s.shading.studiolight_rotate_z=.54
                    s.shading.studiolight_background_alpha=0.
                    s.overlay.show_overlays=False
                    s.show_gizmo=False
                    s.show_region_tool_header=False
                    s.show_region_toolbar=False
                    s.show_region_ui=False
                    s.lens=62
                for a in window.screen.areas:
                    if a.type=='PROPERTIES': a.spaces.active.context='MODIFIER'
                f=0
                move(areas,f)
                print('START',KEYS[i],window.width,window.height,[(a.width,a.height) for a in areas],flush=True)
                stage=2
                return 5.5 if not i else 2.4
            if stage==2:
                move(areas,f)
                stage=3
                return .8
            name=folder/('%04d.png'%(i*frames+f))
            # A window can be occluded or minimized between timer calls.
            # Force redraw before reading the framebuffer and reject stale frames.
            bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP',iterations=2)
            bpy.ops.screen.screenshot(filepath=str(name))
            current=name.read_bytes()
            if current==previous:
                raise RuntimeError('Frozen viewport: '+name.name)
            previous=current
            if f%48==0: print(KEYS[i],f,flush=True)
            f+=60 if sample else 1
            if f>=frames:
                stage=0
                i+=1
                return .18
            move(areas,f)
            return .55 if sample else .012
    except Exception:
        traceback.print_exc()
        bpy.ops.wm.quit_blender()
        return None

bpy.app.timers.register(tick,first_interval=.4,persistent=True)
