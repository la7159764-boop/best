"""Build the consulting room and its Cycles light field. Run from the repository root."""
from pathlib import Path
from math import radians, sin, cos, pi
import random, sys, bpy
from mathutils import Vector

root = Path(__file__).resolve().parents[1]
out = root / "public/office"
tmp = root / "artifacts/office"
for d in (out,tmp): d.mkdir(parents=True, exist_ok=True)
random.seed(19)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.render.engine='CYCLES'
scene.cycles.samples=16
scene.cycles.max_bounces=5
scene.cycles.diffuse_bounces=3
scene.cycles.use_denoising=True
scene.cycles.use_adaptive_sampling=True
scene.cycles.adaptive_threshold=.035
prefs=bpy.context.preferences.addons['cycles'].preferences
scene.cycles.device = "CPU"
for backend in ['OPTIX','CUDA']:
    try:
        prefs.compute_device_type=backend
        prefs.refresh_devices()
        if any(dev.type==backend for dev in prefs.devices):
            for dev in prefs.devices: dev.use=dev.type==backend
            scene.cycles.device='GPU'
            break
    except (TypeError, ValueError, RuntimeError):
        continue
scene.render.resolution_percentage=100
scene.view_settings.view_transform='AgX'
scene.view_settings.look='AgX - Medium High Contrast'
scene.world=bpy.data.worlds.new('Sky')
scene.world.color=(.08,.10,.14)
scene.render.image_settings.file_format='PNG'
scene.render.image_settings.color_mode='RGB'
scene.render.film_transparent=False
def rgb(h):
    return tuple((i/255)**2.2 for i in bytes.fromhex(h))+(1,)
def material(name,tone,emit=0,grain=False):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    m.diffuse_color=rgb(tone)
    nodes,links=m.node_tree.nodes,m.node_tree.links
    p=nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value=rgb(tone)
    p.inputs['Roughness'].default_value=.65
    if emit:
        p.inputs['Emission Color'].default_value=rgb(tone)
        p.inputs['Emission Strength'].default_value=emit
    if grain:
        pos=nodes.new('ShaderNodeNewGeometry')
        stretch=nodes.new('ShaderNodeVectorMath')
        stretch.operation='MULTIPLY'
        stretch.inputs[1].default_value=(18,18,1.8)
        noise=nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value=4
        ramp=nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].color=tuple(c*.34 for c in rgb(tone)[:3])+(1,)
        ramp.color_ramp.elements[1].color=tuple(c*1.65 for c in rgb(tone)[:3])+(1,)
        links.new(pos.outputs['Position'],stretch.inputs[0])
        links.new(stretch.outputs[0],noise.inputs[0])
        links.new(noise.outputs[0],ramp.inputs[0])
        links.new(ramp.outputs[0],p.inputs['Base Color'])
    return m
oak=material('Smoked oak','966244',grain=True)
nut=material('Walnut','543425',grain=True)
ivory=material('Limewash','ecdcc1')
linen=material('Linen','efe3cd')
black=material('Charcoal','302e2b')
gold=material('Satin brass','c59046')
teal=material('Deep eucalyptus','254747')
sea=material('Celadon','709388')
clay=material('Terracotta','b45f3e')
earth=material('Loam','493726')
lamp=material('Light diffuser','ffda94',3)
strip=material('Shelf lighting','ffcc84',5)
plant=[material('Foliage',s) for s in ('284c32','40724e','6b954e')]
floor=material('Warm stone','b5a48b')
cover=[teal,clay,black,ivory,sea,nut]
sys.path.insert(0,str(root/'blender'))
from office_materials import surface, swatches
surface(oak,.44,coat=.17,scan='oak_veneer_02',repeat=.86,strength=.59)
surface(nut,.39,coat=.21,scan='walnut_veneer_02',repeat=.77,strength=.61)
surface(floor,.58,scan='floor_tiles_02',repeat=.28,strength=.46)
surface(ivory,.88,scan='plastered_wall',repeat=.65,strength=.23)
surface(linen,.81,sheen=.22,scan='rough_linen',repeat=2.6)
surface(black,.4,metal=.23,scale=350,strength=.1)
surface(gold,.31,metal=.65,scale=544,strength=.22)
surface(teal,.44,coat=.17,strength=.13)
surface(sea,.79,sheen=.35,scan='poly_wool_herringbone',repeat=2.8,strength=.46)
surface(clay,.78,scan='cotton_jersey',sheen=.18,repeat=2.1)
surface(earth,.98,strength=.73,relief=.003)
surface(lamp,.83,scan='rough_linen',sheen=.28,repeat=3.1)
for m in plant: surface(m,.49,leaf=True,coat=.13,strength=.78,relief=.002)
ceramic=surface(material('Porcelain','e4d8bd'),.29,coat=.51,strength=.09)
paper=surface(material('Ivory paper','f5ebd6'),.86,scale=550,strength=.12)
swatches(material)
objects=[]
def finish(o,m,name):
    o.name=name
    o.data.materials.append(m)
    objects.append(o)
    return o
def box(x,y,z,w,d,h,m,name='Cabinet',bevel=0):
    bpy.ops.mesh.primitive_cube_add(size=1,location=(x,y,z))
    o=bpy.context.object
    o.dimensions=(w,d,h)
    if bevel:
        bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
        b=o.modifiers.new('Edge','BEVEL')
        b.width=bevel
        b.segments=2
        bpy.ops.object.modifier_apply(modifier=b.name)
    return finish(o,m,name)
def cyl(x,y,z,r,h,m,top=None,name='Detail',n=24):
    bpy.ops.mesh.primitive_cone_add(vertices=n,radius1=r,radius2=top if top!=None else r,depth=h,location=(x,y,z))
    return finish(bpy.context.object,m,name)
def plate(x,y,z,r,m):
    o=cyl(x,y,z,r,.008,m)
    o.rotation_euler.x=pi/2
    return o
def light(name,pos,target,energy,tint,size,sy=0):
    data=bpy.data.lights.new(name,'AREA')
    data.energy=energy
    data.color=rgb(tint)[:3]
    data.size=size
    if sy: data.shape='RECTANGLE';data.size_y=sy
    ob=bpy.data.objects.new(name,data)
    scene.collection.objects.link(ob)
    ob.location=pos
    ob.rotation_euler=(Vector(target)-ob.location).to_track_quat('-Z','Y').to_euler()
    return data
def painting(x,y,z,w,h,certificate=False):
    box(x,y,z,w,.052,h,nut,'Frame')
    box(x,y-.028,z,w-.035,.014,h-.035,gold)
    box(x,y-.04,z,w-.061,.012,h-.061,linen)
    if certificate:
        plate(x,y-.052,z+h*.255,h*.061,gold)
        plate(x,y-.059,z+h*.255,h*.044,linen)
        plate(x,y-.066,z+h*.255,h*.034,gold)
        for k in (-1,1):
            box(x+k*w*.29,y-.054,z+h*.26,w*.206,.006,.007,gold)
            box(x+k*w*.225,y-.058,z-h*.26,w*.165,.008,.006,nut)
        for sign in (-1,1):
            box(x,y-.055,z+.061+.013*sign,.39 if sign>0 else .32,.008,.014,nut)
            box(x,y-.054,z+sign*h*.396,w*.856,.005,.008,gold)
            box(x+sign*w*.427,y-.054,z,.007,.005,h*.795,gold)
        for i in range(5):
            box(x,y-.052,z-.012-.023*i,w*(.51 if i==4 else .66),.006,.004,nut)
        plate(x,y-.062,z-h*.26,.039,clay)
    else:
        # Cut-paper mountain silhouettes and a vermilion sun.
        plate(x+w*.17,y-.054,z+h*.145,h*.118,clay)
        for k,m in enumerate([sea,teal,nut]):
            verts=[]; faces=[]
            for i in range(41):
                t=i/40
                u=x+(t-.5)*w*.79
                v=z+h*(.085*sin(t*7+1.3*k)+.04*sin(t*12+3*k)+.008*sin(52*t)-.104*k)
                v=max(z-h*.358,v)
                verts += [(u,y-.061-.007*k,z-h*.36),(u,y-.061-.007*k,v)]
                if i: faces.append((2*i-2,2*i,2*i+1,2*i-1))
            mesh=bpy.data.meshes.new('Mountain')
            mesh.from_pydata(verts,[],faces)
            ob=bpy.data.objects.new('Layers',mesh)
            scene.collection.objects.link(ob)
            finish(ob,m,'Hills')
def pot(x,y,z,s):
    cyl(x,y,z+s*.113,s*.107,s*.226,ceramic,s*.14,'Stoneware')
    cyl(x,y,z+s*.23,s*.135,s*.024,earth)
    # Each leaf has a tapered tip and a folded, curving blade. A local point
    # attribute survives mesh joining and the lightmap UV unwrap.
    for i in range(21):
        a=i*2.4
        l=s*(.41+.32*random.random())
        tilt=.21+1.15*i/21
        verts=[]; faces=[]; attrs=[]
        for j in range(10):
            t=j/9
            reach=l*(sin(tilt)*t+.12*t*t)
            height=z+s*.204+l*(cos(tilt)*t+.19*sin(t*pi)-.095*t*t)
            for k in range(5):
                u=(k-2)*.5
                w=u*s*(.059+.024*(i%3))*max(.014,sin(t*pi)**.79)
                v=reach+abs(w)*.28
                verts.append((x+v*cos(a)-w*sin(a),y+v*sin(a)+w*cos(a),height+.23*abs(w)))
                attrs.append((u,t,0.))
                n=len(verts)-1
                if j and k:faces.append((n-6,n-5,n,n-1))
        mesh=bpy.data.meshes.new('Folded blade')
        mesh.from_pydata(verts,[],faces)
        uv=mesh.attributes.new('LeafUV','FLOAT_VECTOR','POINT')
        for d,co in zip(uv.data,attrs):d.vector=co
        for poly in mesh.polygons:poly.use_smooth=True
        ob=bpy.data.objects.new('Leaf',mesh)
        scene.collection.objects.link(ob)
        finish(ob,plant[i%3],'Leaf')
def books(x,y,z,count,files=False):
    for i in range(count):
        w=.064 if files else random.uniform(.032,.071)
        h=.327 if files else random.uniform(.23,.365)
        m=[sea,ivory,teal][(i//3)%3] if files else cover[random.randint(0,5)]
        box(x+w/2,y,z+h/2,w-.003,.207,h,m,'Binder' if files else 'Book')
        box(x+w/2,y-.106,z+h*.66,w*.64,.006,.11 if files else .045,linen if m!=ivory else gold)
        if files: plate(x+w/2,y-.108,z+.061,.010,black)
        else: box(x+w/2,y-.108,z+.027,w*.92,.004,.009,gold)
        x+=w
def desk_lamp(x,y,z):
    cyl(x,y,z+.018,.15,.036,nut,.14)
    cyl(x,y,z+.044,.116,.018,gold)
    cyl(x,y,z+.24,.021,.41,gold)
    cyl(x,y,z+.455,.226,.236,lamp,.155,'Linen lamp',40)
    cyl(x,y,z+.574,.157,.012,gold)
    cyl(x,y,z+.332,.227,.012,gold)
    cyl(x,y,z+.598,.021,.045,gold)
    light('Reading pool',(x,y,z+.302),(x,y,z),13,'ffba72',.29)
    light('Lamp bounce',(x,y,z+.60),(x,y+.15,z+1),10,'ffbe72',.255)
# Inside: width 10.4m, glazing at y=2.7, camera side open to 11m.
box(0,-4.2,-.045,10.6,14.1,.09,floor,'Floor')
box(0,-4.2,3.23,10.6,14.1,.12,ivory,'Ceiling')
box(0,-11.21,1.59,10.6,.12,3.2,teal,'Door wall')
for side in [-1,1]:
    box(side*5.24,-4.2,1.6,.12,14,3.2,ivory,'Side wall')
    box(side*3.15,2.81,1.59,4.2,.14,3.2,ivory,'Window return')
    box(side*5.135,-4.18,.48,.09,13.8,.96,teal,'Wainscot')
    box(side*5.11,-4.18,.96,.14,13.8,.04,nut)
    box(side*5.10,-4.18,.07,.14,13.8,.13,nut)
    for i in range(5):
        box(side*5.155,1.45-2.58*i,2.1,.065,.092,2.1,oak)
    for i in range(3):
        x=side*5.127
        y=.54-2.58*i
        box(x,y,1.89,.08,1.28,1.31,nut)
        box(x-side*.05,y,1.89,.03,1.19,1.22,linen)
        if (side>0) != (i==1):
            # Botanical relief: alternating pointed leaves bend off the spine.
            box(x-side*.075,y,1.86,.024,.018,.92,nut,'Botanical stem')
            for k in range(10):
                flip=1 if k%2 else -1
                h=1.46+.087*k
                length=.37-.014*k
                verts=[]
                for j in range(9):
                    t=j/8
                    for sign in (-1,1):
                        verts.append((x-side*(.084+.03*sin(t*pi)),y+flip*t*length,
                                      h+.17*t+sign*(.067*sin(pi*t)+.002)))
                mesh=bpy.data.meshes.new('Botanical relief')
                mesh.from_pydata(verts,[],[(j,j+1,j+3,j+2) for j in range(0,16,2)])
                obj=bpy.data.objects.new('Relief',mesh)
                scene.collection.objects.link(obj)
                finish(obj,[teal,sea,clay][(i+k)%3],'Relief')
        else:
            for k in range(4):
                ob=cyl(x-side*(.076+.012*k),y+.12*(k-1),1.84+.079*k,.40-.069*k,.018,
                       [clay,linen,sea,teal][k],n=28)
                ob.rotation_euler.y=pi/2
            for j in range(5):
                box(x-side*.14,y-.39+j*.039,1.79,.014,.012,.56+j*.056,gold,'Brass relief')
        light('Wall wash',(side*4.57,y,2.98),(x,y,1.78),38,'ffddaa',.52)
    # Two soft waiting seats. Keep orbit and dolly paths clear.
    for i in [-1,1]:
        for j in [-1,1]:
            cyl(side*4.72+i*.20,.24+j*.61,.105,.039,.21,nut)
    box(side*4.76,.24,.225,.64,1.62,.141,nut,'Bench plinth',.031)
    box(side*4.76,.24,.375,.665,1.64,.197,sea,'Upholstery',.063)
    box(side*5.035,.24,.672,.17,1.61,.553,teal,'Back',.073)
    for j in [-1,1]:
        box(side*4.8,.24+j*.735,.536,.588,.147,.323,sea,'Armrest',.06)
        ob=box(side*4.839,.24+j*.414,.661,.227,.41,.419,linen if j==1 else clay,'Cushion',.092)
        ob.rotation_euler=(.13*j,-.19*side,.09*j)
    # Side tables, journals, ceramic vessel, picture rails and wall lamps.
    x=side*4.67
    cyl(x,1.62,.047,.234,.045,nut,n=16)
    cyl(x,1.62,.31,.041,.52,gold,n=12)
    cyl(x,1.62,.591,.30,.047,oak,n=24)
    cyl(x,1.62,.74,.093,.26,ceramic,.066,n=16)
    for i in range(3):
        a=box(x+.045*(i-1),1.62,.997,.009,.01,.33,nut,'Stem')
        a.rotation_euler.y=.32*(i-1)
        cyl(x+.10*(i-1),1.62,1.161,.043,.071,clay,.083,n=9)
    for k in [-1,1]:
        y=.54+k*.9
        box(side*5.115,y,1.84,.11,.075,.60,gold)
        cyl(side*5.016,y,1.86,.081,.355,lamp,n=12)
        for dz in [-.182,.182]:cyl(side*5.016,y,1.86+dz,.086,.021,gold,n=12)
        light('Sconce',(side*4.94,y,1.89),(side*5.23,y,1.94),6,'ffd399',.28)
    for j in range(6):
        y=1.86-j*.91
        for k in [-1,1]:
            box(side*5.078,y+k*.412,.51,.026,.025,.681,nut)
            box(side*5.078,y,.51+k*.339,.025,.85,.022,nut)
    # Framed rails and slim library ladder stiles.
    for h in [1.14,1.21,2.92]:
        box(side*5.072,-4.0,h,.036,13.20,.026,nut)
    for k in range(3):
        box(side*4.17,2.34,2.71+.06*k,.572-.053*k,.242,.055,cover[k])
        box(side*4.17,2.216,2.71+.06*k,.492-.053*k,.01,.04,paper)
    # Quiet work alcoves and long timber pelmets.
    box(side*4.97,-4.23,3.015,.44,13.9,.265,nut)
    box(side*4.77,-4.23,2.872,.036,13.9,.016,strip)
    box(side*1.063,2.5,1.51,.123,.4,3.02,nut)
    box(side*.99,2.48,1.65,.032,.127,2.27,gold)
    for i in range(8):
        box(side*(2.43+i*.067),2.562,1.55,.038,.11,3.1,oak)
    # Low cabinets.
    x=side*1.75
    box(x,2.41,.072,1.25,.47,.144,nut)
    box(x,2.385,.452,1.362,.608,.684,oak)
    for k in [-1,1]:
        cx=x+k*.331
        box(cx,2.068,.456,.649,.034,.631,teal)
        box(cx,2.034,.626,.166,.028,.016,gold)
        for sign in [-1,1]:
            box(cx+sign*.277,2.045,.456,.021,.018,.56,teal)
            box(cx,2.045,.456+sign*.268,.557,.018,.021,teal)
    box(x,2.366,.803,1.41,.68,.058,nut,bevel=.012)
    box(x,2.032,.813,1.376,.012,.008,gold)
    pot(side*3.21,1.94,0,1.50)
    for k in range(3):
        box(side*3.97,2.47,.436+.74*k,1.47,.5,.05,oak)
        books(side*3.97-.64,2.434,.461+.74*k,13,k==1)
    for k in [-1,1]:box(side*3.97+k*.743,2.47,1.59,.052,.5,3.18,nut)
    light('Alcove',(side*3.94,2.04,2.78),(side*3.94,2.44,1.0),46,'ffd598',1.04,.22)
box(0,2.75,.30,2.20,.15,.6,teal)
box(0,2.57,.615,2.21,.52,.067,oak)
box(0,2.72,2.99,2.27,.18,.4,ivory)
box(0,2.51,2.756,2.23,.32,.15,nut)
for i in range(6):
    ob=box(0,2.56,2.646-i*.061,2.025,.065,.012,oak,'Blind')
    ob.rotation_euler.x=-.35
for x in (-.822,.822):
    box(x,2.6,1.68,.024,.055,2.15,nut)
    box(x,2.57,1.68,.009,.009,2.15,gold)
box(0,2.6,2.19,2.02,.07,.034,black)
# Left: framed accreditation, warm linen light, appointment files.
painting(-1.728,2.71,1.927,.932,.695,True)
desk_lamp(-1.50,2.293,.832)
books(-2.355,2.46,.832,6,True)
# Brass mantel clock and correspondence tray.
plate(-1.966,2.147,1.048,.167,nut)
plate(-1.966,2.136,1.048,.154,gold)
plate(-1.966,2.126,1.048,.139,paper)
for i in range(12):
    a=pi*i/6
    ob=box(-1.966+.119*sin(a),2.115,1.048+.119*cos(a),.009,.01,.026,black)
    ob.rotation_euler.y=a
for a,l in [(-1.11,.076),(.87,.103)]:
    ob=box(-1.966+l*.5*sin(a),2.106,1.048+l*.5*cos(a),.012,.012,l,black)
    ob.rotation_euler.y=a
plate(-1.966,2.093,1.048,.015,gold)
box(-1.966,2.185,.867,.28,.153,.071,nut)
box(-1.966,2.18,.908,.247,.13,.022,gold)
# Right: art, plant and file trays.
painting(1.741,2.71,1.895,.975,1.046)
pot(1.966,2.33,.832,.872)
for k in range(3):
    box(1.455,2.365,.848+k*.059,.393,.28,.035,paper)
    box(1.455,2.363,.869+k*.059,.404,.286,.008,[clay,teal,nut][k])
# Pencils, file box, layered mats and a brass sculpture.
cyl(1.718,2.214,.911,.055,.158,sea,n=16)
for i in range(5):
    ob=cyl(1.718+(i-2)*.018,2.214,1.011,.007,.218+(.023*i% .04),[nut,clay,gold][i%3],n=6)
    ob.rotation_euler.y=(i-2)*.121
box(1.446,2.35,1.031,.204,.12,.038,nut)
bpy.ops.mesh.primitive_torus_add(major_segments=24,minor_segments=6,major_radius=.104,minor_radius=.012,location=(1.446,2.35,1.153),rotation=(pi/2,.0,.17))
finish(bpy.context.object,gold,'Orbit')
plate(1.478,2.33,1.137,.042,teal)
for side in [-1,1]:
    x=1.74*side
    box(x,2.48,2.75,.81,.19,.048,nut)
    box(x,2.415,2.718,.682,.04,.021,strip)
    light('Art wash',(x,2.349,2.688),(x,2.73,1.85),26,'ffdc9c',.74,.12)
    for y in [-1,-4,-7,-10]:
        cyl(side*2.17,y,3.14,.121,.034,gold)
        cyl(side*2.17,y,3.11,.086,.032,lamp)
        light('Ceiling',(side*2.17,y,3.07),(side*2.17,y,0),48,'ffe1b6',.29)
for i in range(9):
    box(0,1.88-1.5*i,3.092,9.54,.075,.139,oak)
sun=light('Window',(0,2.89,1.7),(0,-1.5,.68),325,'d6ebff',1.98,2.02)
key=light('Overhead',(0,-.60,2.96),(0,0,0),133,'ffecd5',2.75,1.45)
bpy.ops.object.light_add(type='SUN', location=(2,5,7))
day=bpy.context.object
day.rotation_euler=Vector((-.46,-1,-.46)).to_track_quat('-Z','Y').to_euler()
day.data.energy=4.2
day.data.angle=.093
day.data.color=rgb('ffdfa9')[:3]
bpy.ops.object.camera_add(location=(0,-3.95,2.27))
cam=bpy.context.object
scene.camera=cam
cam.rotation_euler=(Vector((0,0,.98))-cam.location).to_track_quat('-Z','Y').to_euler()
cam.data.lens=24.2
def theme(night):
    sun.energy=24 if night else 218
    sun.color=rgb('668dff' if night else 'd6ebff')[:3]
    key.energy=32 if night else 78
    day.data.energy=0 if night else 6.5
    scene.world.color=(.014,.028,.073) if night else (.11,.18,.31)
    scene.view_settings.exposure=-1.49 if night else -.63
def render(name,w,h):
    scene.render.resolution_x=w
    scene.render.resolution_y=h
    scene.render.filepath=str(tmp/(name+'.png'))
    bpy.ops.render.render(write_still=True)
theme(False)
bpy.context.preferences.filepaths.save_version=0
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=str(tmp/'office.blend'),compress=True)
render('check',880,820)

# Each texel stores Cycles direct irradiance, secondary bounces, material
# colour, contact shadow and emission. Unwrap the actual room only once.
bpy.ops.object.select_all(action='DESELECT')
for ob in objects: ob.select_set(True)
bpy.context.view_layer.objects.active=objects[0]
bpy.ops.object.join()
room=bpy.context.object
room.name='ConsultationOffice'
bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
mesh=room.data
# Allocate most of the atlas to the visible feature wall, rather than the
# outside faces of long structural panels.
original=[v.co.copy() for v in mesh.vertices]
for vertex in mesh.vertices:
    v=vertex.co
    if v.y<1.58: v.y=1.58+(v.y-1.58)*.26
    if abs(v.x)>2.6: v.x=(2.6+(abs(v.x)-2.6)*.61)*(1 if v.x>0 else -1)
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(angle_limit=radians(65),island_margin=.0018,margin_method='ADD',scale_to_bounds=True)
bpy.ops.object.mode_set(mode='OBJECT')
for vertex,p in zip(mesh.vertices,original): vertex.co=p
mesh.update()
print('UNWRAPPED',len(mesh.loop_triangles),len(mesh.uv_layers),flush=True)
if not mesh.uv_layers: raise ValueError("missing UV")
targets=[]
for m in mesh.materials:
    nodes=m.node_tree.nodes
    t=nodes.new('ShaderNodeTexImage')
    nodes.active=t
    targets.append(t)
def write(img,name):
    img.save_render(filepath=str(tmp/(name+'.png')),scene=scene)
for night in (False,True):
    name='night' if night else 'day'
    theme(night)
    cam.data.type='PANO'
    cam.data.panorama_type='EQUIRECTANGULAR'
    cam.location=(0,0,1.12)
    cam.rotation_euler=(pi/2,0,0)
    scene.cycles.samples=28
    render(name+'-probe',1536,768)
    scene.cycles.samples=24
    atlas=bpy.data.images.new(name, width=3072, height=3072, float_buffer=True,alpha=False)
    for node in targets: node.image=atlas
    bpy.context.view_layer.objects.active=room
    bpy.ops.object.bake(type='COMBINED',pass_filter={'DIRECT','INDIRECT','DIFFUSE','EMIT'},
                        use_clear=True,margin=6,margin_type='EXTEND')
    write(atlas,name)
    print('BAKED',name,flush=True)
    for node in targets: node.image=None
    bpy.data.images.remove(atlas)
mesh.materials.clear()
bpy.ops.export_scene.gltf(filepath=str(out/'shell.glb'), export_format='GLB',use_selection=True,
    export_materials='NONE',export_animations=False,export_texcoords=True,export_normals=True,
    export_draco_mesh_compression_enable=True,export_draco_mesh_compression_level=6,
    export_draco_position_quantization=16,export_draco_texcoord_quantization=16)
