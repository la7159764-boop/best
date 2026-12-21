"""Build the clothed, articulated campus cast with Blender 5.3."""
import json, re, sys
from pathlib import Path
import bpy
sys.path.insert(0, str(Path(__file__).parent))
import pr5_head
from mathutils import Euler, Vector
import numpy as np

ROOT = Path('artifacts/human').resolve()
SOURCE = Path('blender/fullbody').resolve()
SOURCE.mkdir(exist_ok=True)
OUT = Path('public/anatomy').resolve()
OUT.mkdir(exist_ok=True)
CAST = {
    'student-f': ('female',1.64,'female_casualsuit01','shoes05','ponytail01','eyebrow010'),
    'student-m': ('male',1.76,'male_casualsuit06','shoes06','short01','eyebrow009'),
    'teacher-f': ('female',1.67,'toigo_female_double-breasted_suit','shoes02','long01','eyebrow005'),
    'teacher-m': ('male',1.79,'toigo_male_suit_tie_and_jacket','shoes02','short01','eyebrow009'),
}
spans = dict(spine05=['L5','L4'],spine04=['L3','L2'],spine03=['L1','T12','T11'],
             spine02=['T'+str(i) for i in range(10,5,-1)],spine01=['T'+str(i) for i in range(5,0,-1)],
             neck01=['C7','C6'],neck02=['C5','C4','C3'],neck03=['C2','C1'])
read = lambda p:p.read_text('utf8',errors='ignore')


def obj(path):
    uv, groups, coords = [], {}, []
    faces = groups.setdefault('all',[])
    for line in read(path).splitlines():
        parts=line.split()
        if not parts: continue
        if parts[0]=='v': coords.append(list(map(float,parts[1:4])))
        if parts[0]=='vt': uv.append(list(map(float,parts[1:3])))
        if parts[0]=='g': faces=groups.setdefault(parts[1],[])
        if parts[0]=='f':
            faces.append([(int(s.split('/')[0])-1,int(s.split('/')[1])-1) for s in parts[1:]])
    return np.array(coords), np.array(uv), groups


def target(path):
    delta=np.zeros_like(base)
    data=np.loadtxt(path,encoding='utf8',ndmin=2)
    if not data.size: return delta
    delta[data[:,0].astype(int)]=data[:,1:4]
    return delta


def fit(name):
    file=next(ROOT.rglob(name+'.mhclo'))
    text=read(file)
    def value(key):
        return re.search(r'(?m)^'+key+r'\s+(.+)',text).group(1).strip()
    scale=np.ones(3)
    for k,axis in enumerate('xyz'):
        if axis+'_scale' in text:
            a,b,d=value(axis+'_scale').split()
            scale[k]=abs(body[int(a),k]-body[int(b),k])/float(d)
    rows=[s.split() for s in text.split('verts 0')[1].split('delete_verts')[0].splitlines()
          if s.strip() and s.strip()[0].isdigit()]
    indices=np.array([[int(r[0])]*3 if len(r)==1 else list(map(int,r[:3])) for r in rows])
    coeff=np.array([[1,0,0] if len(r)==1 else list(map(float,r[3:6])) for r in rows])
    offsets=np.array([[0,0,0] if len(r)<9 else list(map(float,r[6:9])) for r in rows])
    verts=np.sum(body[indices]*coeff[:,:,None],axis=1)+offsets*scale
    weights=sum(W[indices[:,i]]*coeff[:,i,None] for i in range(3))
    if 'delete_verts' in text and name in (clothing, shoes):
        for start,end in re.findall(r'(\d+)(?:\s*-\s*(\d+))?',text.split('delete_verts')[1]):
            hidden.update(range(int(start),int(end or start)+1))
    raw,uv,groups=obj(file.parent/value('obj_file'))
    assert len(verts)==len(raw),(name,len(verts),len(raw))
    mat=(file.parent/value('material')).resolve()
    texture=re.search(r'(?im)^diffuseTexture\s+(.+)',read(mat))
    return verts,weights,uv,sum(groups.values(),[]),mat.parent/texture.group(1).strip(),indices,coeff


def armature():
    data=bpy.data.armatures.new('Spine24')
    rig=bpy.data.objects.new('Anatomy',data)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active=rig
    bpy.ops.object.mode_set(mode='EDIT')
    def anchor(info):
        if info['strategy']=='VERTEX': return xyz[info['vertex_index']]
        if info['strategy']=='MEAN': return xyz[info['vertex_indices']].mean(0)
        return xyz[list({v for f in groups[info['cube_name']] for v,t in f})].mean(0)
    for name,spec in schema.items():
        start,end=anchor(spec['head']),anchor(spec['tail'])
        chain=spans.get(name,[name])
        for i,key in enumerate(chain):
            bone=data.edit_bones.new(key)
            bone.head=start+(end-start)*i/len(chain)
            bone.tail=start+(end-start)*(i+1)/len(chain)
    for name,spec in schema.items():
        prev=spec['parent']
        prev=spans.get(prev,[prev])[-1]
        for key in spans.get(name,[name]):
            if prev: data.edit_bones[key].parent=data.edit_bones[prev]
            prev=key
    # Each side of the rib cage follows its own thoracic level.
    for side,sign in [('L',1),('R',-1)]:
        for n in range(1,13):
            rib=data.edit_bones.new(f'Rib{n}.{side}')
            rib.parent=data.edit_bones['T'+str(n)]
            rib.head=rib.parent.head
            rib.tail=np.array(rib.head)+[sign*(.11-.0018*(n-6)**2),-.062,-.028]
        def extra(name,parent,start,end):
            bone=data.edit_bones.new(name+'.'+side)
            bone.parent=data.edit_bones[parent+'.'+side]
            bone.head=start
            bone.tail=end
            return bone
        def at(name):
            return np.array(data.edit_bones[name+'.'+side].head)
        wrist=at('wrist')
        towards=at('finger3-1')-wrist
        across=at('finger5-1')-at('finger2-1')
        # Use the actual hand plane so left and right mirror at the radial edge.
        for row,names in enumerate([('scaphoid','lunate','triquetrum','pisiform'),
                                    ('trapezium','trapezoid','capitate','hamate')]):
            for i,name in enumerate(names):
                start=wrist+towards*(.05+row*.17)+across*(i-1.5)*.22
                if name=='pisiform': start+=np.cross(towards,across)*sign*1.65
                parent='wrist' if not row else ['scaphoid','scaphoid','lunate','triquetrum'][i]
                extra(name,parent,start,start+towards*.15)
        for i,parent in enumerate(('trapezium','trapezoid','capitate','hamate','hamate')):
            child='finger1-1' if not i else 'metacarpal'+str(i)
            data.edit_bones[child+'.'+side].parent=data.edit_bones[parent+'.'+side]
        ankle=at('foot')
        fore=at('toe3-1')-ankle
        across=at('toe5-1')-at('toe1-1')
        extra('talus','foot',ankle,ankle+.19*fore)
        extra('calcaneus','talus',ankle+[0,.035,-.037],ankle+.24*fore+[0,0,-.035])
        extra('navicular','talus',ankle+.21*fore-.15*across,ankle+.33*fore-.15*across)
        extra('cuboid','calcaneus',ankle+.26*fore+.3*across,ankle+.51*fore+.3*across)
        for i,n in enumerate(('medial','intermediate','lateral')):
            p=ankle+.34*fore+(i-2)*across*.19
            extra(n,'navicular',p,p+.17*fore)
        for i,parent in enumerate(('medial','intermediate','lateral','cuboid','cuboid'),1):
            name='toe'+str(i)+'-1'
            target=at(name)
            meta=extra('MT'+str(i),parent,ankle+.51*(target-ankle),target)
            data.edit_bones[name+'.'+side].parent=meta
    bpy.ops.object.mode_set(mode='OBJECT')
    # Map every named anatomical connection onto its controlling transform.
    connections=json.loads(Path('blender/articulations.json').read_text('utf8'))
    for link in connections:
        b=data.bones[link['driver']]
        b['connections']=b.get('connections','')+link['a']+' / '+link['b']+' ('+link['joint']+')\n'
    return rig


def tailor(garment,faces):
    # Start the cloth solver outside the actual shaped body's collision shell.
    from mathutils.bvhtree import BVHTree
    tree=BVHTree.FromPolygons(xyz.tolist(),[[i for i,t in f] for f in groups['body']])
    p=convert(garment)
    edges={tuple(sorted((v,f[i-1][0]))) for f in faces for i,(v,_) in enumerate(f)}
    edges=np.array(sorted(edges))
    a,b=edges.T
    count=np.bincount(edges.ravel(),minlength=len(p)).clip(1)[:,None]
    for _ in range(3):
        adjust=np.zeros_like(p)
        for i,v in enumerate(p):
            point,normal,_,dist=tree.find_nearest(v,.048)
            if point is None: continue
            gap=np.dot(v-np.array(point),normal)
            if gap<.006:
                adjust[i]=np.array(normal)*min(.006-gap,.011)
        avg=np.zeros_like(p)
        np.add.at(avg,a,adjust[b])
        np.add.at(avg,b,adjust[a])
        p+=.68*adjust+.32*avg/count
    return p[:,[0,2,1]]*[1/unit,1/unit,-1/unit]+origin


def finish_surface(tree,bsdf,tex,label):
    nodes=tree.nodes
    links=tree.links
    if label in ('Dermis','Hair','Brows'):
        tint=nodes.new('ShaderNodeMixRGB')
        tint.blend_type='MULTIPLY'
        tint.inputs[0].default_value=1
        tint.inputs[2].default_value={'Hair':(.39,.36,.34,1.),'Brows':(.6,.56,.51,1.),
                                      'Dermis':(1.,.91,.84,1.)}[label]
        tex.location=(-790,315)
        tint.location=(-360,315)
        links.new(tex.outputs['Color'],tint.inputs[1])
        links.new(tint.outputs[0],bsdf.inputs['Base Color'])
    if label in ('Brows','Lashes'):
        coverage=nodes.new('ShaderNodeMath')
        coverage.operation='MULTIPLY'
        coverage.location=(-330,-80)
        coverage.inputs[1].default_value=1.7 if label=='Brows' else 1.12
        coverage.use_clamp=True
        links.new(tex.outputs['Alpha'],coverage.inputs[0])
        links.new(coverage.outputs[0],bsdf.inputs['Alpha'])
    if label not in ('Garment','Dermis'): return
    cloth=label=='Garment'
    texco=nodes.new('ShaderNodeTexCoord')
    texco.location=(-1050,-210)
    noise=nodes.new('ShaderNodeTexNoise')
    noise.location=(-800,-210)
    noise.inputs['Scale'].default_value=830 if cloth else 1020
    noise.inputs['Detail'].default_value=2
    noise.inputs['Roughness'].default_value=.58
    links.new(texco.outputs['Object'],noise.inputs['Vector'])
    height=noise.outputs['Fac']
    if cloth:
        fiber=nodes.new('ShaderNodeTexWave')
        fiber.location=(-795,-640)
        fiber.inputs['Scale'].default_value=212
        fiber.inputs['Distortion'].default_value=1.2
        fiber.bands_direction='DIAGONAL'
        links.new(texco.outputs['Object'],fiber.inputs['Vector'])
        interlace=nodes.new('ShaderNodeMixRGB')
        interlace.location=(-550,-455)
        interlace.blend_type='MULTIPLY'
        interlace.inputs[0].default_value=.42
        links.new(height,interlace.inputs[1])
        links.new(fiber.outputs['Color'],interlace.inputs[2])
        height=interlace.outputs[0]
        bsdf.inputs['Sheen Weight'].default_value=.18
    bump=nodes.new('ShaderNodeBump')
    bump.location=(-245,-285)
    bump.inputs['Strength'].default_value=.24 if cloth else .13
    bump.inputs['Distance'].default_value=.00024 if cloth else .00008
    links.new(height,bump.inputs['Height'])
    links.new(bump.outputs[0],bsdf.inputs['Normal'])
    rough=nodes.new('ShaderNodeMapRange')
    rough.location=(-490,5)
    rough.inputs['To Min'].default_value=.69 if cloth else .43
    rough.inputs['To Max'].default_value=.89 if cloth else .63
    links.new(noise.outputs['Fac'],rough.inputs['Value'])
    links.new(rough.outputs[0],bsdf.inputs['Roughness'])


def material(label,source):
    mat=bpy.data.materials.new(label)
    mat.use_nodes=True
    tree=mat.node_tree
    bsdf=tree.nodes.get('Principled BSDF')
    tex=tree.nodes.new('ShaderNodeTexImage')
    tex.location=(-410,250)
    size=1024 if label=='Dermis' else 512
    if not mobile and label in ('Dermis','Garment','Hair'): size*=2
    path=ROOT/'maps'/str(size)/source.resolve().relative_to(ROOT)
    tex.image=bpy.data.images.load(str(path))
    tree.links.new(tex.outputs['Color'],bsdf.inputs['Base Color'])
    if label in ('Hair','Brows','Lashes','Eyes'):
        tree.links.new(tex.outputs['Alpha'],bsdf.inputs['Alpha'])
        mat.surface_render_method='DITHERED'
    bsdf.inputs['Roughness'].default_value={'Eyes':.27,'Dermis':.54,'Garment':.84,'Hair':.58}.get(label,.65)
    if label=='Dermis':
        bsdf.inputs['Subsurface Weight'].default_value=.075
        bsdf.inputs['Subsurface Scale'].default_value=.0012
    if not exporting: finish_surface(tree,bsdf,tex,label)
    return mat


def build(label,vertices,weights,uv,faces,tex,shapes=None):
    # OBJ uses +Y up and +Z forward. Convert to Blender metres.
    if label=='Dermis':
        neck_plane=pr5_head.eye_height(rig)-(.128 if sex=='female' else .141)
        faces=[f for f in faces if all(xyz[i,2]<=neck_plane for i,t in f)]
    if label=='Dermis' and exporting:
        faces=[f for f in faces if min(xyz[i,2] for i,t in f)>neck_plane-.033 or not all(i in hidden for i,_ in f)]
    used=np.unique([i for f in faces for i,t in f])
    ids=np.zeros(len(vertices),int)
    ids[used]=np.arange(len(used))
    points=convert(vertices[used])
    mesh=bpy.data.meshes.new(label)
    mesh.from_pydata(points.tolist(),[],[[int(ids[i]) for i,t in f] for f in faces])
    mesh.update()
    layer=mesh.uv_layers.new()
    layer.data.foreach_set('uv',np.array([uv[t] for f in faces for i,t in f],dtype='f').ravel())
    mesh.polygons.foreach_set('use_smooth',np.ones(len(faces),dtype=bool))
    ob=bpy.data.objects.new(label,mesh)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(material(label,tex))
    bpy.context.view_layer.objects.active=ob
    weights=weights[used]
    # Distribute each original axial influence along the actual vertebral levels.
    for col,key in enumerate(schema):
        w=weights[:,col]
        if w.max()<.0001: continue
        chain=spans.get(key,[key])
        if len(chain)>1:
            centers=np.array([rig.data.bones[b].center.z for b in chain])
            loc=np.interp(points[:,2],centers,np.arange(len(chain)))
        for k,b in enumerate(chain):
            vals=w if len(chain)==1 else w*np.maximum(1-abs(loc-k),0)
            if not np.any(vals>.0001): continue
            group=ob.vertex_groups.new(name=b)
            for i in np.flatnonzero(vals>.0001): group.add([int(i)],float(min(1,vals[i])),'REPLACE')
    # Keep all atlas boundaries continuous. Split broad influences rather
    # than appending unrelated weights on top of the original skin.
    for side,sign in [('L',1),('R',-1)]:
        for src,names,amount in [
                ('wrist',['scaphoid','lunate','triquetrum','pisiform','trapezium','trapezoid','capitate','hamate'],.45),
                ('foot',['talus','calcaneus','cuboid','navicular','medial','intermediate','lateral']+['MT'+str(i) for i in range(1,6)],.64)]:
            suffix='.'+side
            group=ob.vertex_groups.get(src+suffix)
            if group is None: continue
            centers=np.array([rig.data.bones[n+suffix].center for n in names])
            children=[ob.vertex_groups.new(name=n+suffix) for n in names]
            for v in mesh.vertices:
                w=next((g.weight for g in v.groups if g.group==group.index),0.)
                if w<.005: continue
                k=int(np.argmin(np.sum((centers-points[v.index])**2,axis=1)))
                group.add([v.index],w*(1-amount),'REPLACE')
                children[k].add([v.index],w*amount,'REPLACE')
        for i in range(1,13):
            group=ob.vertex_groups.get('T'+str(i))
            if group is None: continue
            rib=ob.vertex_groups.new(name=f'Rib{i}.{side}')
            for v in mesh.vertices:
                x,depth,z=points[v.index]
                if sign*x<.008 or depth>.03: continue
                w=next((g.weight for g in v.groups if g.group==group.index),0.)
                if w<.005: continue
                portion=w*.34*min(1,(sign*x-.008)/.045)
                group.add([v.index],w-portion,'REPLACE')
                rib.add([v.index],portion,'REPLACE')
    if exporting and not mobile and label in ('Dermis','Garment','Lashes','Brows'):
        # Subdivide each relative shape through the same Catmull-Clark stencil.
        sub=ob.modifiers.new('Surface','SUBSURF')
        sub.levels=1
        sub.render_levels=1
        sub.use_limit_surface=False
        def sample(coords):
            mesh.vertices.foreach_set('co',coords.astype('f').ravel())
            mesh.update()
            dg=bpy.context.evaluated_depsgraph_get()
            ev=ob.evaluated_get(dg).data
            result=np.empty(len(ev.vertices)*3,dtype='f')
            ev.vertices.foreach_get('co',result)
            return result
        sampled={n:sample(convert(vertices[used]+d[used])) for n,d in (shapes or {}).items()}
        sample(points)
        bpy.ops.object.modifier_apply(modifier=sub.name)
    else:
        sampled={n:convert(vertices[used]+d[used]).astype('f').ravel() for n,d in (shapes or {}).items()}
    if exporting and label=='Garment':
        solid=ob.modifiers.new('Tailored lining','SOLIDIFY')
        solid.thickness=.0018
        solid.offset=.6
        solid.use_quality_normals=True
        # Solidify appends an inner copy of the surface. Transfer the same
        # relative muscle motion to both walls, retaining the seam thickness.
        basis=np.empty(len(mesh.vertices)*3,dtype='f')
        mesh.vertices.foreach_get('co',basis)
        bpy.ops.object.modifier_apply(modifier=solid.name)
        lined=np.empty(len(mesh.vertices)*3,dtype='f')
        mesh.vertices.foreach_get('co',lined)
        assert len(lined)==len(basis)*2
        sampled={n:lined+np.tile(shape-basis,2) for n,shape in sampled.items()}
    if shapes:
        ob.shape_key_add(name='Basis')
        for name,d in shapes.items():
            sk=ob.shape_key_add(name=name)
            sk.data.foreach_set('co',sampled[name])
            sk.value=0.0
    mod=ob.modifiers.new('Musculoskeletal deformation','ARMATURE')
    mod.object=rig
    mod.use_deform_preserve_volume=True
    ob.parent=rig
    if not exporting:
        if label=='Dermis':
            ob.modifiers.new('Body collision','COLLISION')
            ob.collision.thickness_outer=.003
            # The collider sees the complete body. Only occluded faces are
            # hidden downstream, and artists can toggle the mask at any time.
            group=ob.vertex_groups.new(name='Covered')
            # Give the shirt collar a full ring of skin behind its front edge.
            group.add([i for i,v in enumerate(used) if v in hidden and
                       xyz[v,2]<neck_plane-(.064 if abs(xyz[v,0])<.092 else .033)],1.,'REPLACE')
            mask=ob.modifiers.new('Under clothing','MASK')
            mask.vertex_group=group.name
            mask.invert_vertex_group=True
        if label=='Garment':
            pin=ob.vertex_groups.new(name='Attachment')
            for i,(x,y,z) in enumerate(points):
                pin.add([i],.98 if z>height*.78 or abs(z-height*.57)<.045 else .68,'REPLACE')
            sim=ob.modifiers.new('Tailoring','CLOTH')
            sim.settings.vertex_group_mass=pin.name
            sim.settings.quality=6
            sim.settings.use_dynamic_mesh=True
            sim.collision_settings.use_collision=True
            sim.collision_settings.distance_min=.003
            sim.collision_settings.use_self_collision=True
            sim.collision_settings.self_distance_min=.003
            sim.collision_settings.collision_quality=4
            sim.point_cache.frame_end=90
        if label in ('Dermis','Garment','Eyes'):
            sub=ob.modifiers.new('Detail','SUBSURF')
            sub.levels=1
            sub.render_levels=2
        if label=='Garment':
            solid=ob.modifiers.new('Fabric thickness','SOLIDIFY')
            solid.thickness=.0018
            solid.offset=1.
    return ob


def convert(p):
    return (p-origin)[:,[0,2,1]]*[unit,-unit,unit]


def create():
    global rig,hidden
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rig=armature()
    hidden=set()
    pieces=[('Garment',clothing),('Shoes',shoes),('Teeth','teeth_base'),('Tongue','tongue01')]
    for label,name in pieces:
        verts,w,uv,faces,tex,ids,cf=fit(name)
        if label=='Garment': verts=tailor(verts,faces)
        if label=='Shoes' and role=='student-f':
            # Taper the sock above the heel so it fits inside the jeans.
            local=convert(verts)
            for sign in (-1,1):
                rows=(local[:,0]*sign>0)&(local[:,2]>.09)
                z=local[rows,2]
                inset=.40*np.clip((z-.09)/.035,0,1)
                center=sign*(.17-.067*(z-.10))
                local[rows,0]+=(center-local[rows,0])*inset
                local[rows,1]+=(-.024-local[rows,1])*inset
            verts=local[:,[0,2,1]]*[1/unit,1/unit,-1/unit]+origin
        selected=['Open'] if label in ('Teeth','Tongue') else []
        if label=='Garment': selected=list(muscles)
        shapes={n:np.sum(deltas[n][ids]*cf[:,:,None],axis=1) for n in selected}
        build(label,verts,w,uv,faces,tex,shapes)
    skin=next((ROOT/'skins'/('young_asian_'+sex)).glob('*.png'))
    dermis=build('Dermis',body,W,base_uv,groups['body'],skin,deltas)
    pr5_head.attach(role,rig,mobile,exporting,dermis)

    if not exporting:
        bpy.context.scene.frame_set(2)
        bpy.context.view_layer.update()
        bpy.context.scene.frame_set(1)
        bpy.context.view_layer.objects.active=bpy.data.objects['Garment']
        bpy.context.scene.view_settings.look='AgX - Medium High Contrast'
        bpy.context.scene.view_settings.exposure=-.16
        for screen in bpy.data.screens:
            for a in screen.areas:
                if a.type!='VIEW_3D': continue
                s=a.spaces.active
                s.shading.type='MATERIAL'
                s.shading.studio_light='city.exr'
                s.shading.studiolight_rotate_z=.54
                s.overlay.show_overlays=False
                s.region_3d.view_perspective='ORTHO'
                s.region_3d.view_rotation=Euler((np.pi/2,0,.16),'XYZ').to_quaternion()
                s.region_3d.view_location=Vector((0,0,height/2))
                s.region_3d.view_distance=2.45
        bpy.context.preferences.filepaths.save_version=0
        bpy.context.scene['authoring_role']=role
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=str(SOURCE/(role+'.blend')),compress=True)
    else:
        dest=OUT/('mobile' if mobile else '')
        dest.mkdir(exist_ok=True)
        bpy.ops.export_scene.gltf(filepath=str(dest/(role+'.glb')),export_format='GLB',
            export_animations=False,export_try_sparse_sk=True,export_morph_normal=False,export_morph=True,export_yup=True,
            export_image_format='WEBP',export_image_quality=91,export_unused_images=False)


base,base_uv,groups=obj(ROOT/'base.obj')
schema=json.loads(read(ROOT/'rig.default.json'))
raw_weights=json.loads(read(ROOT/'weights.default.json'))['weights']
W=np.zeros((len(base),len(schema)),dtype='f')
for col,key in enumerate(schema):
    a=np.array(raw_weights[key])
    if a.size: W[a[:,0].astype(int),col]=a[:,1]
units=ROOT/'targets/faceunits'
def action(*keys):
    return sum(target(units/(k+'.target')) for k in keys)
deltas={'Blink':action('eyeBlinkLeft','eyeBlinkRight'),'Open':action('jawOpen'),
        'Smile':action('mouthSmileLeft','mouthSmileRight'),'Round':action('mouthPucker'),
        'Brow':action('browInnerUp'),'Wide':action('mouthStretchLeft','mouthStretchRight')}
muscles={name+'_'+side.upper():target(ROOT/f'{side}-{region}-muscle-incr.target.gz')
         for name,region in (('Shoulder','upperarm-shoulder'),('UpperArm','upperarm'),
                             ('Forearm','lowerarm'),('Thigh','upperleg'),('Calf','lowerleg'))
         for side in ('l','r')}
deltas.update(muscles)
args=sys.argv[sys.argv.index('--')+1:]
for role in [r for r in CAST if not args or r in args]:
    sex,height,clothing,shoes,hair,brows=CAST[role]
    def macro(k): return target(ROOT/(k+'.target.gz'))
    age=.22 if role.startswith('teacher') else 0
    muscle=.17 if sex=='male' else .07
    body=base+(.9-age)*macro(f'asian-{sex}-young')+.1*macro(f'caucasian-{sex}-young')+age*macro(f'asian-{sex}-old')
    body+=(1-muscle)*macro(f'universal-{sex}-young-averagemuscle-averageweight')+muscle*macro(f'universal-{sex}-young-maxmuscle-averageweight')
    if role=='teacher-m':
        body+=.27*macro('head-age-incr')+.13*macro('head-scale-horiz-incr')+.17*macro('chin-prominent-incr')
        body+=.48*macro('head-square')+.22*macro('chin-width-incr')+.13*macro('nose-scale-vert-incr')
    if role=='teacher-f': body+=.19*macro('head-age-incr')+.09*macro('chin-prominent-incr')
    if role=='student-f': body+=.29*macro('head-round')
    # A light lip seal and lower-lid support at rest. All poses remain relative.
    body+=.042*action('mouthClose')+.065*action('mouthShrugLower')
    body+=.13*action('eyeSquintLeft','eyeSquintRight')
    if age: body+=.055*action('mouthSmileLeft','mouthSmileRight')
    for part in muscles.values(): body+=.04*part
    for side in ('l','r'):
        body+=macro(side+'-eye-height2-incr')*(.15 if sex=='female' else .09)
        body+=macro(side+'-cheek-volume-incr')*(.18 if not age else .085)
    body+=macro('mouth-cupidsbow-width-incr')*.11
    surface=body[list({v for f in groups['body'] for v,t in f})]
    unit=height/np.ptp(surface[:,1])
    origin=np.array([0,surface[:,1].min(),0])
    xyz=convert(body)
    for exporting,mobile in ([(True,True)] if 'quick' in args else [(True,False),(True,True),(False,False)]): create()
