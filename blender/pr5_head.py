"""PR #5 head transplant, in source millimetres until final neck alignment.
Input GLBs are read-only. Run through blender/anatomy.py.
"""
from pathlib import Path
import hashlib, json, math
import bpy, bmesh
import numpy as np

# Source anatomy (x,y of mouth, y of eyes, interocular half width, face depth,
# lower cutting plane, posterior rise, target lip depth).
FIT={
    'student-f': (4,1080.5,1140,32,101,1035,0,.144),
    'student-m': (4.3,1079.5,1137.8,32,53,1035,16,.156),
    'teacher-f': (2.7,1078,1134,29.8,48,1034,0,.154),
    'teacher-m': (-3.5,1091,1151.4,31,41,1044,25,.158),
}
# Rigid vertical offsets in metres seat each original chin over the existing
# teeth. They affect neither facial distances nor the original body armature.
SINK={'student-f':.006,'student-m':.014,'teacher-f':.010,'teacher-m':.012}
BLOBS={'student-f':'5f89bad421d92e52f504f9567d8e5a786f1706e3',
       'student-m':'13208a3106d0b7795100850862f3b7fed3c01952',
       'teacher-f':'86471e1fba85af766576788acc5740daaaf12d2a',
       'teacher-m':'69d75fb488ffe9cb993a3ab0775ef33831385086'}
ROOT=Path('artifacts/head').resolve()
ROOT.mkdir(exist_ok=True,parents=True)


def fade(t):
    u=np.clip(t,0,1)
    return u*u*(3-2*u)


def read_source(role):
    data=Path('public/models',role+'.glb').read_bytes()
    assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==BLOBS[role]
    end=20+int.from_bytes(data[12:16],'little')
    doc=json.loads(data[20:end])
    def view(i):
        info=doc['bufferViews'][i]
        start=end+8+info.get('byteOffset',0)
        return data[start:start+info['byteLength']]
    primitive=doc['meshes'][0]['primitives'][0]
    def read(idx,dtype,n):
        a=doc['accessors'][idx]
        return np.frombuffer(view(a['bufferView']),dtype).reshape(-1,n)
    for im in doc['images']:
        (ROOT/(role+im['name']+'.png')).write_bytes(view(im['bufferView']))
    return (read(primitive['attributes']['POSITION'],'<f4',3)*1000,
            read(primitive['attributes']['TEXCOORD_0'],'<f4',2),
            read(primitive['indices'],'<u4',3))


ROLE_TINT={
    'student-f':(.99,.94,.82,1.),'student-m':(.90,.93,.82,1.),
    'teacher-f':(.96,.90,.76,1.),'teacher-m':(1.07,1.08,.96,1.)}
SKIN_WARM=(1.0,.90,.865)


def srgb_to_linear(c):
    c=np.clip(c,0.,1.)
    return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)


def shader(role,mobile,exporting):
    material=bpy.data.materials.new('PR5')
    material.use_nodes=True
    tree=material.node_tree
    bsdf=tree.nodes.get('Principled BSDF')
    def image(name,y,linear=False):
        tex=tree.nodes.new('ShaderNodeTexImage')
        tex.location=(-690,y)
        tex.image=bpy.data.images.load(str(ROOT/(role+'texture_'+name+'.png')))
        if mobile and name!='diffuse': tex.image.scale(1024,1024)
        if linear: tex.image.colorspace_settings.name='Non-Color'
        return tex.outputs['Color']
    link=tree.links.new
    tint=tree.nodes.new('ShaderNodeMixRGB')
    tint.location=(-330,360)
    tint.blend_type='MULTIPLY'
    tint.inputs[0].default_value=1.
    tint.inputs[2].default_value=ROLE_TINT[role]
    link(image('diffuse',400),tint.inputs[1])
    link(tint.outputs[0],bsdf.inputs['Base Color'])
    normal=tree.nodes.new('ShaderNodeNormalMap')
    normal.location=(-285,-375)
    normal.inputs['Strength'].default_value=.52
    link(image('normal',-350,True),normal.inputs['Color'])
    link(normal.outputs[0],bsdf.inputs['Normal'])
    split=tree.nodes.new('ShaderNodeSeparateColor')
    split.location=(-330,50)
    link(image('metallic-texture_roughness',35,True),split.inputs[0])
    link(split.outputs[1],bsdf.inputs['Roughness'])
    bsdf.inputs['Metallic'].default_value=0
    if not exporting:
        skin_shader(material,bsdf,tint.outputs[0],split.outputs[1],normal)
    return material


def skin_shader(material, bsdf, base, roughness, normal_node):
    """3D-animation studio skin. PR5 uses a single atlas for skin, frames and hair."""
    tree=material.node_tree
    link=tree.links.new
    def node(kind,x,y,label):
        n=tree.nodes.new('ShaderNode'+kind)
        n.location=(x,y)
        n.label=label
        return n
    def plug(socket,value):
        if hasattr(value,'node'): link(value,socket)
        else: socket.default_value=value
    def mathop(op,a,b,x,y,clamp=False):
        n=node('Math',x,y,op.title())
        n.operation=op
        n.use_clamp=clamp
        plug(n.inputs[0],a)
        plug(n.inputs[1],b)
        return n.outputs[0]
    def mixval(fac,a,b,x,y,label='Mix'):
        n=node('Mix',x,y,label)
        n.data_type='FLOAT'
        n.clamp_factor=True
        plug(n.inputs['Factor'],fac)
        plug(n.inputs['A'],a)
        plug(n.inputs['B'],b)
        return n.outputs['Result']
    def tint(color,mask,factor,x,y):
        n=node('MixRGB',x,y,'Skin · local tint')
        n.blend_type='MULTIPLY'
        plug(n.inputs[0],mask)
        link(color,n.inputs[1])
        n.inputs[2].default_value=(*factor,1.)
        return n.outputs[0]
    bsdf.location=(1060,240)
    tree.nodes.get('Material Output').location=(1420,240)
    region=node('Attribute',-720,1060,'R blush · G eye · B lips · A skin-geom')
    region.attribute_name='Face zones'
    split=node('SeparateColor',-460,1070,'Facial masks')
    link(region.outputs['Color'],split.inputs[0])
    cheek,eye,lip=split.outputs[:3]
    skin_geom=region.outputs['Alpha']
    # Isolate skin from dark hair, brows, glasses and painted eyes using both
    # texture luminance and geometric head region (protecting light bangs & crown).
    lum=node('RGBToBW',-120,120,'Pigment')
    link(base,lum.inputs[0])
    ramp=node('MapRange',90,95,'Skin isolation')
    ramp.interpolation_type='SMOOTHSTEP'
    ramp.inputs['From Min'].default_value=.052
    ramp.inputs['From Max'].default_value=.24
    link(lum.outputs[0],ramp.inputs[0])
    use_geom=mathop('MULTIPLY',ramp.outputs[0],skin_geom,240,175,clamp=True)
    use=mathop('MULTIPLY',use_geom,mathop('SUBTRACT',1.,eye,80,420,clamp=True),390,253,clamp=True)
    color=tint(base,use,SKIN_WARM,115,830)
    color=tint(color,mathop('MULTIPLY',cheek,use,240,940,clamp=True),(1.055,.815,.78),395,830)
    color=tint(color,lip,(1.08,.75,.77),642,830)
    # Crisp, lively 3D-animation iris depth and catchlights tightly clipped to
    # the real palpebral aperture (never spilling onto lower eyelids).
    coords=node('Attribute',-590,1720,'Corneal coordinates')
    coords.attribute_name='Orbital position'
    def disc(x,y,radius,at):
        d=node('VectorMath',-330,at,'Iris falloff')
        d.operation='DISTANCE'
        link(coords.outputs['Vector'],d.inputs[0])
        d.inputs[1].default_value=(x,y,0)
        falloff=node('MapRange',-90,at,'Feather')
        falloff.interpolation_type='SMOOTHSTEP'
        falloff.inputs['From Min'].default_value=radius*.42
        falloff.inputs['From Max'].default_value=radius
        falloff.inputs['To Min'].default_value=1
        falloff.inputs['To Max'].default_value=0
        link(d.outputs['Value'],falloff.inputs[0])
        return falloff.outputs[0]
    centre=disc(0.,0.,4.85,1450)
    color=tint(color,mathop('MULTIPLY',centre,eye,210,1180,clamp=True),(.32,.26,.24),685,1140)
    link(color,bsdf.inputs['Base Color'])
    gleam=disc(1.18,1.35,.96,1780)
    dot=disc(-1.55,-.95,.42,2100)
    dots=mathop('ADD',gleam,mathop('MULTIPLY',dot,.55,130,2110),380,1830)
    bsdf.inputs['Emission Color'].default_value=(1.,.97,.92,1.)
    link(mathop('MULTIPLY',mathop('MULTIPLY',dots,eye,560,1820),1.32,740,1820),bsdf.inputs['Emission Strength'])
    # Match Dermis/NeckJoin SSS (0.14) cleanly across the lower throat seam
    # while keeping full 3D-animation subsurface glow (0.38) on face & ears.
    bsdf.subsurface_method='BURLEY'
    bsdf.inputs['IOR'].default_value=1.42
    bsdf.inputs['Subsurface Radius'].default_value=(1.,.36,.20)
    bsdf.inputs['Subsurface Scale'].default_value=.0028
    sss_seam=node('Attribute',-720,860,'Throat SSS fade')
    sss_seam.attribute_name='Throat fade'
    sss_w=mixval(sss_seam.outputs['Fac'],.38,.14,420,310,'Face-to-Throat SSS')
    link(mathop('MULTIPLY',use,sss_w,645,280),bsdf.inputs['Subsurface Weight'])
    bsdf.inputs['Diffuse Roughness'].default_value=.18
    bsdf.inputs['Sheen Roughness'].default_value=.45
    bsdf.inputs['Sheen Tint'].default_value=(1.,.90,.84,1.)
    link(mathop('MULTIPLY',use,.16,645,150),bsdf.inputs['Sheen Weight'])
    # Separate roughness & specular for hair vs skin vs lips vs eyes so dark
    # hair has a soft matte animation finish instead of glossy plastic glare.
    hair_rough=mathop('ADD',mathop('MULTIPLY',roughness,.20,-40,-170),.64,150,-170,clamp=True)
    skin_rough=mathop('ADD',mathop('MULTIPLY',roughness,.22,-40,-290),.34,150,-290,clamp=True)
    spec=mixval(use,hair_rough,skin_rough,350,-230,'Hair/Skin Roughness')
    spec=mixval(lip,spec,.25,540,-230,'Lip Roughness')
    spec=mixval(eye,spec,.07,730,-230,'Eye Roughness')
    link(spec,bsdf.inputs['Roughness'])
    spec_lvl=mixval(use,.20,.44,540,-90,'Hair/Skin Specular')
    spec_lvl=mixval(eye,spec_lvl,.70,730,-90,'Eye Specular')
    link(spec_lvl,bsdf.inputs['Specular IOR Level'])
    bsdf.inputs['Coat Roughness'].default_value=.08
    coat=mathop('ADD',mathop('MULTIPLY',eye,.46,560,40),mathop('MULTIPLY',lip,.15,560,-20),750,20,clamp=True)
    link(coat,bsdf.inputs['Coat Weight'])
    # Soften scanned normal noise on skin while retaining hair strand relief.
    norm_str=mixval(use,.48,.34,120,-480,'Normal Strength')
    link(norm_str,normal_node.inputs['Strength'])
    tco=node('TexCoord',-600,-865,'Undeformed coordinates')
    noise=node('TexNoise',-319,-865,'Fine skin grain')
    noise.inputs['Scale'].default_value=1450.
    noise.inputs['Detail'].default_value=2.5
    noise.inputs['Roughness'].default_value=.55
    link(tco.outputs['Object'],noise.inputs['Vector'])
    bump=node('Bump',610,-765,'Micro relief')
    bump.inputs['Distance'].default_value=.00007
    link(mathop('MULTIPLY',use,.10,320,-725),bump.inputs['Strength'])
    link(noise.outputs['Fac'],bump.inputs['Height'])
    link(normal_node.outputs[0],bump.inputs['Normal'])
    link(bump.outputs['Normal'],bsdf.inputs['Normal'])


def align_dermis_material(role, ob, skin, top_z, exporting):
    """Match Dermis/NeckJoin color, SSS, sheen and roughness to HeadPR5 throat."""
    mat=skin.active_material
    if mat is None or not mat.use_nodes: return
    # Measure median front-throat diffuse RGB on HeadPR5 vs Dermis atlas.
    hp=ob.data
    hmat=hp.materials[0]
    htex=next(nd.image for nd in hmat.node_tree.nodes if nd.type=='TEX_IMAGE' and 'diffuse' in nd.image.name)
    w,h=htex.size
    pix=np.empty(len(htex.pixels),np.float32); htex.pixels.foreach_get(pix); pix=pix.reshape(h,w,4)
    uvs=np.empty(len(hp.loops)*2,np.float32); hp.uv_layers.active.data.foreach_get('uv',uvs); uvs=uvs.reshape(-1,2)
    vidx=np.empty(len(hp.loops),np.int32); hp.loops.foreach_get('vertex_index',vidx)
    hp_vs=np.array([v.co[:] for v in hp.vertices])
    throat=(np.abs(hp_vs[vidx,0])<.042)&(hp_vs[vidx,1]<-.02)&(np.abs(hp_vs[vidx,2]-top_z)<.010)
    if throat.sum()<12:
        throat=(np.abs(hp_vs[vidx,0])<.055)&(hp_vs[vidx,1]<-.01)&(np.abs(hp_vs[vidx,2]-top_z)<.018)
    tu=np.clip((uvs[throat,0]*w).astype(int),0,w-1)
    tv=np.clip((uvs[throat,1]*h).astype(int),0,h-1)
    head_rgb=np.median(pix[tv,tu,:3],axis=0)
    dtex=next(nd.image for nd in mat.node_tree.nodes if nd.type=='TEX_IMAGE')
    dw,dh=dtex.size
    dpix=np.empty(len(dtex.pixels),np.float32); dtex.pixels.foreach_get(dpix); dpix=dpix.reshape(dh,dw,4)
    du,dv=int(.378*dw),int(.933*dh)
    derm_rgb=np.median(dpix[dv-6:dv+6,du-6:du+6,:3],axis=(0,1))
    # Match in linear rendering space including ROLE_TINT and studio SKIN_WARM.
    head_lin=srgb_to_linear(head_rgb)*np.array(ROLE_TINT[role][:3])
    if not exporting: head_lin=head_lin*np.array(SKIN_WARM)
    derm_lin=srgb_to_linear(derm_rgb)
    ratio=np.clip(head_lin/np.maximum(derm_lin,1e-4),.70,1.35)
    tree=mat.node_tree
    bsdf=tree.nodes.get('Principled BSDF')
    if exporting:
        # glTF multiplies baseColorTexture by baseColorFactor when fed through MixRGB.
        tint=tree.nodes.new('ShaderNodeMixRGB')
        tint.blend_type='MULTIPLY'
        tint.inputs[0].default_value=1.
        tint.inputs[2].default_value=(float(ratio[0]),float(ratio[1]),float(ratio[2]),1.)
        tex_node=next(nd for nd in tree.nodes if nd.type=='TEX_IMAGE')
        tree.links.new(tex_node.outputs['Color'],tint.inputs[1])
        tree.links.new(tint.outputs[0],bsdf.inputs['Base Color'])
        return
    # Update existing MixRGB multiply tint created by anatomy.finish_surface.
    mix=next((nd for nd in tree.nodes if nd.type=='MIX_RGB' and nd.blend_type=='MULTIPLY'),None)
    if mix is not None:
        mix.inputs[2].default_value=(float(ratio[0]),float(ratio[1]),float(ratio[2]),1.)
    bsdf.subsurface_method='BURLEY'
    bsdf.inputs['IOR'].default_value=1.42
    bsdf.inputs['Subsurface Radius'].default_value=(1.,.36,.20)
    bsdf.inputs['Subsurface Scale'].default_value=.0024
    bsdf.inputs['Subsurface Weight'].default_value=.14
    bsdf.inputs['Diffuse Roughness'].default_value=.18
    bsdf.inputs['Specular IOR Level'].default_value=.44
    bsdf.inputs['Sheen Weight'].default_value=.16
    bsdf.inputs['Sheen Roughness'].default_value=.45
    bsdf.inputs['Sheen Tint'].default_value=(1.,.90,.84,1.)
    for nd in tree.nodes:
        if nd.type=='MAP_RANGE':
            nd.inputs['To Min'].default_value=.39
            nd.inputs['To Max'].default_value=.48
        elif nd.type=='BUMP':
            nd.inputs['Strength'].default_value=.09
            nd.inputs['Distance'].default_value=.00007


def orbital_normals(mesh,src,eye,width,lip,depth):
    # Retain the actual cheek, brow and bridge curvature. Average neighbouring
    # normals smoothly across lower-lid scan creases without moving any vertex.
    mesh.update()
    nx=np.array([v.normal[:] for v in mesh.vertices])
    edges=np.empty(2*len(mesh.edges),dtype='i')
    mesh.edges.foreach_get('vertices',edges)
    a,b=edges.reshape(-1,2).T
    x,y,z=src.T
    front=fade((z-depth+37)/18)
    face=front*fade((68-abs(x))/20)*fade((eye+44-y)/22)*fade((y-lip+47)/20)
    # Extra-gentle normal smoothing on the under-eye/lower-lid seam to remove
    # harsh scan creases (e.g. student-m) while keeping exact vertex positions.
    under_eye=front*fade((21-abs(abs(x)-width))/7)*fade((y-(eye-16))/5)*fade(((eye-1.5)-y)/3.5)
    for _ in range(2):
        dot=(nx[a]*nx[b]).sum(1)
        w_face=fade((dot-.18)/.63)
        w_eye=fade((dot+.15)/.85)
        eu=np.maximum(under_eye[a],under_eye[b])
        weight=(w_face*(1.-eu)+w_eye*eu)[:,None]
        avg=nx.copy()
        np.add.at(avg,a,nx[b]*weight)
        np.add.at(avg,b,nx[a]*weight)
        avg/=np.maximum(np.linalg.norm(avg,axis=1)[:,None],1.e-7)
        strength=np.clip(.34*face+.48*under_eye,0.,.78)[:,None]
        nx+=(avg-nx)*strength
        nx/=np.maximum(np.linalg.norm(nx,axis=1)[:,None],1.e-7)
    mesh.normals_split_custom_set_from_vertices(nx.tolist())


def zones(mesh,src,eye,width,lip,depth,cut):
    x,y,z=src.T
    front=fade((z-depth+38)/17)
    blush=np.exp(-((abs(x)-37)/20)**2-((y-eye+23)/14)**2)
    tip=np.exp(-(x/11)**2-((y-lip-22)/11)**2)
    ear=fade((abs(x)-54)/14)*fade((34-abs(y-eye+12))/16)*fade((z-depth+95)/22)*fade((depth-22-z)/22)
    # Tightly restrict eye specular/coat to the palpebral fissure (not lower lid).
    iris=1.-fade((np.hypot((abs(x)-width)/10.5,(y-eye)/3.6)-.45)/.52)
    mouth=1.-fade((np.hypot(x/26,(y-lip-.0023*x*x)/7.4)-.52)/.60)
    # Geometric skin domain: 1 on face/ears/throat, 0 on hair crown and back locks.
    top_hair=fade((y-(eye+46+8*fade((46-abs(x))/18)))/18)
    back_hair=fade((depth-70-z)/22)*(1.-ear)
    skin_geom=np.clip((1.-top_hair)*(1.-back_hair),0.,1.)
    warmth=np.maximum(front*np.maximum(blush,tip*.48),ear*.52)
    colors=np.column_stack([warmth,front*iris,front*mouth,skin_geom])
    mask=mesh.color_attributes.new(name='Face zones',type='FLOAT_COLOR',domain='POINT')
    mask.data.foreach_set('color',colors.astype('f').ravel())
    # Smoothly transition SSS weight down near the lower neck cut to match NeckJoin.
    throat_fade=fade((cut+26-y)/22)
    tf=mesh.attributes.new('Throat fade',type='FLOAT',domain='POINT')
    tf.data.foreach_set('value',throat_fade.astype('f'))
    orbital=mesh.attributes.new('Orbital position',type='FLOAT_VECTOR',domain='POINT')
    axis=x-np.where(x>0,width,-width)
    offset=np.column_stack([axis,y-eye,0.*z])
    orbital.data.foreach_set('vector',offset.astype('f').ravel())


def source_mesh(role,mobile):
    cx,lip,eye,width,depth,cut,rise,forward=FIT[role]
    p,uv,tri=read_source(role)
    # Raise the posterior section of the cut above the original shirt and tie.
    # The ponytail and long hair remain on the far side of the cutting surface.
    def plane(x,z):
        if role=='student-f':
            return cut-241*fade((-z-76)/40)
        if role=='teacher-f':
            return cut-240*fade((-z-65)/62)
        return cut+rise*fade((-z-18)/70)
    p[:,0]-=cx
    p[:,1]-=plane(p[:,0],p[:,2])
    keep=p[tri,1].max(1)>0
    if role.endswith('-f'):
        # Lower locks are fused to the old white shirt. Keep only the dark
        # hair side of that boundary and discard disconnected cloth fragments.
        tex=bpy.data.images.load(str(ROOT/(role+'texture_diffuse.png')))
        pixels=np.empty(len(tex.pixels),np.float32)
        tex.pixels.foreach_get(pixels)
        w,h=tex.size
        coords=(uv[tri].mean(1)*[w,h]).astype(int)
        red=pixels.reshape(h,w,4)[h-1-coords[:,1],coords[:,0],0]
        bpy.data.images.remove(tex)
        below=(p[tri,1]+plane(p[tri,0],p[tri,2])).mean(1)<cut
        keep &= ~below | (red<.34)
        if role=='teacher-f':
            keep &= ~below | (np.abs(p[tri,0].mean(1))<96)
    tri=tri[keep]
    coords,ix=np.unique(p[tri].reshape(-1,3),axis=0,return_inverse=True)
    faces=ix.reshape((-1,3))
    keep=np.sort(np.unique(np.sort(faces,axis=1),axis=0,return_index=True)[1])
    tri,ix=tri[keep],faces[keep]
    mesh=bpy.data.meshes.new('PR5')
    mesh.from_pydata(coords.tolist(),[],ix.reshape((-1,3)).tolist())
    tex=mesh.uv_layers.new()
    tex.data.foreach_set('uv',(uv[tri]*[1,-1]+[0,1]).astype('f').ravel())
    bm=bmesh.new()
    bm.from_mesh(mesh)
    bpy.data.meshes.remove(mesh)
    bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),
                           dist=.00002,plane_co=(0,0,0),plane_no=(0,1,0),clear_inner=True)
    bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=.005)
    # Remove disconnected remnants of the donor's torso below the haircut.
    pending=set(bm.verts)
    unused=[]
    while pending:
        seed=pending.pop()
        part=[seed]
        for v in part:
            for e in v.link_edges:
                u=e.other_vert(v)
                if u in pending:
                    part.append(u)
                    pending.remove(u)
        if len(part)<25 or max(v.co.y for v in part)<20: unused.extend(part)
    if unused:bmesh.ops.delete(bm,geom=unused,context='VERTS')
    xyz=np.array([v.co[:] for v in bm.verts])
    xyz[:,1]+=plane(xyz[:,0],xyz[:,2])
    for v,co in zip(bm.verts,xyz): v.co=co
    def at_face(pt):
        x,y,z=pt
        return z>depth-36 and (((abs(x)-width)/24)**2+((y-eye)/15)**2<1 or
                               (x/33)**2+((y-lip)/17)**2<1)
    count=len(bm.faces)
    # A single adaptive pass splits long edges, retaining the UV islands.
    selected=[e for e in bm.edges if at_face((e.verts[0].co+e.verts[1].co)*.5)
              and e.calc_length()>(4.8 if mobile else 2.75)]
    # Always split across to the opposite corner. A fan triangulation can
    # instead connect a midpoint back to both ends, leaving a zero-area face.
    for edge in sorted(selected,key=lambda e:-e.calc_length()):
        if not edge.is_valid: continue
        adjacent=[(f,next(v for v in f.verts if v not in edge.verts))
                  for f in edge.link_faces if len(f.verts)==3]
        _,mid=bmesh.utils.edge_split(edge,edge.verts[0],.5)
        for f,opposite in adjacent:
            bmesh.utils.face_split(f,mid,opposite)
    # Form a true oral opening. Split only the lip line between the commissures.
    def seam(x):
        return lip+.0023*x*x+(.032*x if role=='teacher-m' else 0)
    for v in bm.verts: v.co.y-=seam(v.co.x)
    faces=[f for f in bm.faces if abs(f.calc_center_median().x)<27 and
           abs(f.calc_center_median().y)<9 and f.calc_center_median().z>depth-24]
    geom=set(faces)
    for f in faces: geom.update(f.edges);geom.update(f.verts)
    result=bmesh.ops.bisect_plane(bm,geom=list(geom),dist=.00001,plane_co=(0,0,0),plane_no=(0,1,0))
    edges=[e for e in result['geom_cut'] if isinstance(e,bmesh.types.BMEdge)
           and all(abs(v.co.x)<21.5 and v.co.z>depth-21 for v in e.verts)]
    assert len(edges)>3
    bmesh.ops.split_edges(bm,edges=edges)
    bmesh.ops.triangulate(bm,faces=[f for f in bm.faces if len(f.verts)>3])
    bm.verts.index_update()
    lower={v.index for v in bm.verts if abs(v.co.y)<.0001 and v.is_boundary and
           all(f.calc_center_median().y<0 for f in v.link_faces)}
    for v in bm.verts: v.co.y+=seam(v.co.x)
    mesh=bpy.data.meshes.new('HeadPR5')
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    mesh.validate()
    assert not mesh.validate()
    mesh['before_refinement']=count
    mesh['after_refinement']=len(mesh.polygons)
    print('DONOR',role,'clipped',count,'refined',len(mesh.polygons),'lower lip',len(lower),flush=True)
    return mesh,lower


def eye_height(rig):
    return sum(rig.data.bones['eye.'+side].head_local.z for side in 'LR')/2


def attach(role,rig,mobile,exporting,skin):
    cx,lip,eye,width,depth,cut,rise,forward=FIT[role]
    height=eye_height(rig)-SINK[role]
    mesh,lower=source_mesh(role,mobile)
    src=np.array([v.co[:] for v in mesh.vertices])
    x,y,z=src.T
    center=lip+.0023*x*x+(.032*x if role=='teacher-m' else 0)
    dy=y-center
    front=fade((z-depth+43)/18)
    # Wrap the collar cut towards the host neck. Hair hangs behind the shoulders.
    neck=fade((cut+28-y)/24)*fade((z+116)/42) if role.endswith('-f') else fade((cut+rise+6-y)/25)*fade((depth-12-z)/21)
    # A rigid translation in millimetres. Never stretch one axis to fit the host.
    q=np.column_stack((x*.001,(depth-z)*.001-forward,height+(y-eye)*.001))
    if role.endswith('-f'):
        hair=fade((-z-63)/47)*fade((cut+27-y)/116)
        q[:,1]+=hair*(.028 if role=='student-f' else .048)
    neck*=fade((lip-29-y)/10)*fade((depth-37-z)/15)
    q[:,0]*=1.-.07*neck
    q[:,1]+=neck*({'student-f':0,'student-m':.016,'teacher-f':.012,'teacher-m':.021}[role])
    mesh.vertices.foreach_set('co',q.astype('f').ravel())
    mesh.polygons.foreach_set('use_smooth',np.ones(len(mesh.polygons),dtype=bool))
    ob=bpy.data.objects.new('HeadPR5',mesh)
    bpy.context.collection.objects.link(ob)
    if not exporting: zones(mesh,src,eye,width,lip,depth,cut)
    mesh.materials.append(shader(role,mobile,exporting))
    ob.parent=rig
    ob.modifiers.new('Facial deformation','ARMATURE').object=rig
    ob['pr_blob']=BLOBS[role]
    ob['source_eye_height']=height
    eye_dx=abs(x)-width
    eye_dy=y-eye
    pupil=(1-fade((np.hypot(eye_dx/9,eye_dy/6)-.43)/.72))*front
    # Keep the irises driven by the two original ocular bones.
    skull=ob.vertex_groups.new(name='head')
    skull.add(list(range(len(q))),1.,'REPLACE')
    for sign,side in [(1,'L'),(-1,'R')]:
        group=ob.vertex_groups.new(name='eye.'+side)
        for i in np.flatnonzero((pupil>.001)&(x*sign>0)):
            w=.72*pupil[i]
            group.add([int(i)],float(w),'REPLACE')
            skull.add([int(i)],float(1-w),'REPLACE')
    if role.endswith('-f'):
        # Damp the ends of the long locks against the upper back when looking sideways.
        group=ob.vertex_groups.new(name='T1')
        follow=hair*fade((cut+9-y)/145)*.83
        for i in np.flatnonzero(follow>.001):
            group.add([int(i)],float(follow[i]),'REPLACE')
            skull.add([int(i)],float(1-follow[i]),'REPLACE')
    ob.shape_key_add(name='Basis')
    def key(name,dx=0,dz=0,up=0):
        result=q.copy()
        for i,offset in enumerate([dx,-dz,up]):result[:,i]+=offset*.001
        shape=ob.shape_key_add(name=name)
        shape.data.foreach_set('co',result.astype('f').ravel())
        shape.value=0
    # Orbicularis oculi: upper lids descend farther than lower lids rise.
    radius=17.8 if role!='teacher-m' else 13.0
    lid=front*(1-fade((abs(eye_dx)-radius*.67)/(radius*.62)))
    lid*=1-fade((abs(eye_dy)-6)/10)
    key('Blink',up=-(eye_dy+1.3)*lid*.97,dz=.52*lid)
    chin=front*(1-fade((abs(x)-20)/40))*fade((y-cut-1)/24)
    bottom=(dy<-.0001).astype(float)
    bottom[list(lower)]=1
    gap=bottom*(1-fade((abs(x)-6)/15))*(1-fade((-dy-4)/24))*front
    jaw=chin*fade((-dy)/15)
    # A small jaw arc around the ear line combined with anterior glide.
    # This is the end pose of the existing Open channel, in millimetres.
    hinge=eye-39
    pitch=.198
    reach=z-depth+93
    drop=(y-hinge)*(math.cos(pitch)-1)-reach*math.sin(pitch)
    advance=reach*(math.cos(pitch)-1)+(y-hinge)*math.sin(pitch)+6.0
    key('Open',up=-17*gap+drop*jaw*(1-gap),dz=advance*jaw*(1-gap)-1.8*gap)
    mouth=front*(1-fade((np.hypot(x/34,dy/18)-.44)/.72))
    key('Round',dx=-x*.31*mouth,dz=5.1*mouth)
    key('Wide',dx=x*.21*mouth,up=dy*.045*mouth)
    corners=front*np.exp(-((abs(x)-22)/14)**2-(dy/14)**2)
    cheek=front*np.exp(-((abs(x)-35)/17)**2-((dy-16)/17)**2)
    key('Smile',dx=.13*x*corners,up=5.9*corners+2.3*cheek,dz=-2.1*corners+1.2*cheek)
    brow=front*np.exp(-(eye_dx/22)**2-((eye_dy-19)/9)**2)
    key('Brow',up=5.8*brow)
    mesh.update()
    orbital_normals(mesh,src,eye,width,lip,depth)
    graft_collar(ob,skin,rig,role,exporting)
    assert not ob.data.validate()
    return ob

def boundaries(ob):
    bm=bmesh.new()
    bm.from_mesh(ob.data)
    bm.verts.index_update()
    remaining={e for e in bm.edges if e.is_boundary}
    result=[]
    while remaining:
        edge=remaining.pop()
        loop=list(edge.verts)
        while loop[-1]!=loop[0]:
            others=[e for e in loop[-1].link_edges if e in remaining]
            if not others:break
            e=others[0]
            remaining.remove(e)
            loop.append(e.other_vert(loop[-1]))
        if len(loop)>6: result.append([v.index for v in loop[:-1]])
    bm.free()
    return result

def relax_collar(vs,faces,n,m,num_mid):
    """Smooth intermediate transition rings without moving either stitched seam."""
    idx=np.array(faces)
    free=(np.arange(len(vs))>=n)&(np.arange(len(vs))<len(vs)-m)
    # Build vertex adjacency for gentle Laplacian smoothing of free rows.
    edges=np.vstack([idx[:,[0,1]],idx[:,[1,2]],idx[:,[2,0]]])
    edges=np.vstack([edges,edges[:,::-1]])
    count=np.bincount(edges[:,0],minlength=len(vs)).clip(1)[:,None]
    for _ in range(28):
        avg=np.zeros_like(vs)
        np.add.at(avg,edges[:,0],vs[edges[:,1]])
        avg/=count
        vs[free]+=(avg[free]-vs[free])*.46
    # Eliminate any folded or inverted patch while keeping both boundaries fixed.
    start=vs.copy()
    for _ in range(120):
        tri=vs[idx]
        radial=tri.mean(1)+[0,.03,0]
        radial[:,2]=0
        radial/=np.maximum(1.e-9,np.linalg.norm(radial,axis=1)[:,None])
        spans=np.roll(tri,-1,axis=1)-np.roll(tri,1,axis=1)
        normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        area=(normal*radial).sum(1)
        goal=.000004*np.linalg.norm(spans,axis=2).max(1)
        bad=area<goal
        if not np.any(bad):break
        selected=idx[bad]
        grad=np.cross(spans[bad],radial[bad,None,:])*free[selected,None]
        length=(grad**2).sum((1,2))
        scale=.38*(goal[bad]-area[bad])/np.maximum(length,1.e-14)
        step=scale[:,None,None]*grad
        correction=np.zeros_like(vs)
        np.add.at(correction,selected,step)
        vs[:]=start+np.clip(vs+np.clip(correction,-.00025,.00025)-start,-.0045,.0045)
    return vs


def graft_collar(ob,skin,rig,role,exporting):
    # Stitch matching positions and weights across the material split. A zipper
    # triangulation connects bottom(n) to the first azimuth-matched ring(m),
    # followed by regular quad-strips to top(m) for crease-free shading.
    def loop(obj,top):
        p=np.array([v.co[:] for v in obj.data.vertices])
        candidates=boundaries(obj)
        if top:
            # The mouth is the most anterior loop, never use it for the collar.
            centers=[a for a in candidates if p[a,2].min()<eye_height(rig)-.088 and
                     p[a,1].min()<-.055 and np.ptp(p[a,0])>.053]
            assert centers, (role,[(len(a),p[a].min(0)) for a in candidates])
            ids=max(centers,key=lambda a:-p[a,1].min())
            if role=='teacher-f':
                # The nape and waterfall of hair form one contour in this scan.
                # Isolate the skin arc starting at the centre of the throat.
                zmax=eye_height(rig)-SINK[role]+(FIT[role][5]-FIT[role][2])*.001
                front=int(np.argmin(p[ids,1]))
                def walk(step):
                    result=[]
                    for n in range(1,len(ids)):
                        k=ids[(front+step*n)%len(ids)]
                        if p[k,2]<zmax-.00015 or abs(p[k,0])>.052:break
                        result.append(k)
                    return result
                ids=list(reversed(walk(-1)))+[ids[front]]+walk(1)
        else:
            ids=max(candidates,key=lambda a:np.mean(p[a,2]))
        ids=np.array(ids)
        pos=p[ids]
        if np.sum(pos[:,0]*np.roll(pos[:,1],-1)-pos[:,1]*np.roll(pos[:,0],-1))<0:
            ids=ids[::-1]
        if top and role=='teacher-f':
            a,b=p[ids[-1]],p[ids[0]]
            extra=[]
            for t in np.linspace(0,1,26)[1:-1]:
                mid=(a+b)/2
                v=mid+(a-b)*math.cos(math.pi*t)/2
                v[1]+=.041*math.sin(t*math.pi)
                extra.append(v)
            positions=np.vstack([p[ids],extra])
            ids=np.r_[ids,[-1]*len(extra)]
        else: positions=p[ids]
        first=np.argmin(positions[:,1]+abs(positions[:,0]))
        positions=np.roll(positions,-first,axis=0)
        ids=np.roll(ids,-first)
        lengths=np.linalg.norm(np.roll(positions,-1,axis=0)-positions,axis=1)
        return positions,ids,np.r_[0.,np.cumsum(lengths)/lengths.sum()]
    bottom,bi,bt=loop(skin,False)
    top,ti,tt=loop(ob,True)
    assert top[:,2].min()>bottom[:,2].max()
    align_dermis_material(role,ob,skin,float(top[:,2].mean()),exporting)
    n,m=len(bottom),len(top)
    # Match bottom samples to top vertices by unwrapped azimuth around the neck
    # axis so vertical ribs stay untwisted and avoid diagonal shadow creases.
    axis_xy=.5*(bottom[:,:2].mean(0)+top[:,:2].mean(0))
    def unwrapped_phase(pts):
        ang=np.arctan2(pts[:,0]-axis_xy[0],-(pts[:,1]-axis_xy[1]))
        u=np.unwrap(ang)
        if u[-1]<u[0]: u=u[0]+(u[0]-u)
        u=(u-u[0])/(2*math.pi)
        return np.maximum.accumulate(np.clip(u,0.,1.))
    b_ang=np.r_[unwrapped_phase(bottom),1.]
    t_ang=unwrapped_phase(top)
    low_matched=np.column_stack([np.interp(t_ang,b_ang,np.r_[v,v[0]]) for v in bottom.T])
    ratios=(.20,.40,.60,.80)
    vertices=list(bottom)
    faces=[]
    rings=[(0,n,bt)]
    for ratio in ratios:
        row=low_matched*(1-ratio)+top*ratio
        vertices.extend(row)
        rings.append((len(vertices)-m,m,tt))
    rings.append((len(vertices),m,tt))
    vertices.extend(top)
    vs=np.array(vertices)
    # Zipper only the first layer (bottom n -> first intermediate ring m).
    a,na,_=rings[0]
    b,nb,_=rings[1]
    lo=vs[a+np.arange(na+1)%na][:,None,:]
    hi=vs[b+np.arange(nb+1)%nb][None,:,:]
    def cost(x,y,z):
        normal=np.cross(y-x,z-x)
        radial=(x+y+z)/3+[0,.03,0]
        radial[:,:,2]=0
        area=np.linalg.norm(normal,axis=-1)
        dot=(normal*radial).sum(-1)/np.maximum(area*np.linalg.norm(radial,axis=-1),1.e-20)
        diag=y-z
        return (diag**2).sum(-1)*1.e6 + np.maximum(.18-dot,0)**2*1.e5
    ca=cost(lo[:-1],lo[1:],hi)
    cb=cost(hi[:,:-1],lo,hi[:,1:])
    path=np.zeros((na+1,nb+1),dtype=bool)
    score=np.zeros((na+1,nb+1))
    for i in range(na+1):
        for j in range(nb+1):
            if not i and not j: continue
            u=score[i-1,j]+ca[i-1,j] if i else np.inf
            v=score[i,j-1]+cb[i,j-1] if j else np.inf
            path[i,j]=u<=v
            score[i,j]=min(u,v)
    i,j=na,nb
    while i or j:
        if path[i,j]:
            faces.append((a+i-1,a+i%na,b+j%nb))
            i-=1
        else:
            faces.append((b+j-1,a+i%na,b+j%nb))
            j-=1
    # Regular quad strips for the upper layers (all rings have exact length m).
    for (r0,_,_),(r1,_,_) in zip(rings[1:],rings[2:]):
        for k in range(m):
            kn=(k+1)%m
            v00,v01,v10,v11=r0+k,r0+kn,r1+k,r1+kn
            if np.linalg.norm(vs[v00]-vs[v11])<=np.linalg.norm(vs[v01]-vs[v10]):
                faces.append((v00,v01,v11))
                faces.append((v00,v11,v10))
            else:
                faces.append((v00,v01,v10))
                faces.append((v01,v11,v10))
    vertices=relax_collar(np.array(vertices),faces,n,m,len(ratios)).tolist()
    mesh=bpy.data.meshes.new('NeckJoin')
    mesh.from_pydata(vertices,[],faces)
    mesh.update()
    mesh.polygons.foreach_set('use_smooth',np.ones(len(faces),dtype=bool))
    # Derive smooth shading normals from the actual relaxed geometry so geometric
    # and shading normals agree closely (eliminating Cycles shadow-terminator lines).
    vs=np.array(vertices)
    real_n=np.array([v.normal[:] for v in mesh.vertices])
    eidx=np.empty(2*len(mesh.edges),dtype='i')
    mesh.edges.foreach_get('vertices',eidx)
    ea,eb=eidx.reshape(-1,2).T
    for _ in range(3):
        sm=real_n.copy()
        np.add.at(sm,ea,real_n[eb])
        np.add.at(sm,eb,real_n[ea])
        real_n=sm/np.maximum(1.e-7,np.linalg.norm(sm,axis=1)[:,None])
    ns=real_n.copy()
    ns[:n]=np.array([skin.data.vertices[i].normal[:] for i in bi])
    head=ob.data
    head.update()
    hnorm=np.array([v.normal[:] for v in head.vertices])
    top_n=real_n[-m:].copy()
    for k,i in enumerate(ti):
        if i!=-1: top_n[k]=hnorm[i]*.45+real_n[len(vs)-m+k]*.55
    top_n/=np.maximum(1.e-7,np.linalg.norm(top_n,axis=1)[:,None])
    ns[-m:]=top_n
    # Gently blend interior rows near boundaries while keeping geometry-aligned normals.
    lower_n=np.column_stack([np.interp(t_ang,b_ang,np.r_[v,v[0]]) for v in ns[:n].T])
    for j,ratio in enumerate(ratios):
        boundary_n=lower_n*(1-ratio)+top_n*ratio
        sl=slice(n+j*m,n+(j+1)*m)
        ns[sl]=real_n[sl]*.78+boundary_n*.22
    ns/=np.maximum(1.e-7,np.linalg.norm(ns,axis=1)[:,None])
    mesh.normals_split_custom_set_from_vertices(ns.tolist())
    # Reuse the exact same normals at the boundary on HeadPR5. Preserve the
    # custom orbital normals and all UV seams, including the long hair.
    split=np.empty((len(head.loops),3),dtype='f')
    head.corner_normals.foreach_get('vector',split.ravel())
    indices=np.empty(len(head.loops),dtype='i')
    head.loops.foreach_get('vertex_index',indices)
    matched=ti>=0
    seam=np.zeros_like(hnorm)
    seam[ti[matched]]=ns[-m:][matched]
    boundary=np.isin(indices,ti[matched])
    split[boundary]=seam[indices[boundary]]
    head.normals_split_custom_set(split.tolist())
    join=bpy.data.objects.new('NeckJoin',mesh)
    bpy.context.collection.objects.link(join)
    join.parent=rig
    join.modifiers.new('Cervical blend','ARMATURE').object=rig
    # Inherit Dermis exact boundary UV along the lower zig-zag seam so texture
    # color is pixel-identical across the stitch, fading smoothly to throat center.
    mesh.materials.append(skin.active_material)
    uv=mesh.uv_layers.new()
    dm_uvs=np.empty(len(skin.data.loops)*2,dtype='f')
    skin.data.uv_layers.active.data.foreach_get('uv',dm_uvs)
    dm_uvs=dm_uvs.reshape(-1,2)
    dm_vi=np.empty(len(skin.data.loops),dtype='i')
    skin.data.loops.foreach_get('vertex_index',dm_vi)
    v_to_uv={}
    for vi_val,uv_val in zip(dm_vi,dm_uvs):
        if vi_val not in v_to_uv: v_to_uv[int(vi_val)]=uv_val
    bot_uv=np.array([v_to_uv.get(int(i),np.array([.378,.920])) for i in bi],dtype=float)
    bot_uv_matched=np.column_stack([np.interp(t_ang,b_ang,np.r_[c,c[0]]) for c in bot_uv.T])
    uv_center=np.median(bot_uv,axis=0)
    top_uv=np.array([[uv_center[0]+v[0]*.04,uv_center[1]] for v in top],dtype=float)
    uv_rows=[bot_uv]
    for ratio in ratios:
        uv_rows.append(bot_uv_matched*(1.-ratio)+top_uv*ratio)
    uv_rows.append(top_uv)
    uvs=np.vstack(uv_rows)
    uv.data.foreach_set('uv',uvs[[l.vertex_index for l in mesh.loops]].astype('f').ravel())
    def weights(i):
        return {skin.vertex_groups[g.group].name:g.weight for g in skin.data.vertices[i].groups
                if skin.vertex_groups[g.group].name in rig.data.bones}
    row_ratios=(*ratios,1.0)
    for k,pt in enumerate(vertices):
        if k<n: w=weights(bi[k])
        else:
            nearest=np.argmin(np.linalg.norm(bottom-pt,axis=1))
            ratio=row_ratios[(k-n)//m]
            w={name:v*(1-ratio) for name,v in weights(bi[nearest]).items()}
            w['head']=w.get('head',0)+ratio
        for name,value in w.items():
            if value>0:
                group=join.vertex_groups.get(name) or join.vertex_groups.new(name=name)
                group.add([k],value,'REPLACE')
    # The host's throat participates in the jaw shape. Carry its exact
    # displacement onto the duplicated lower boundary and fade it to the skull.
    join.shape_key_add(name='Basis')
    delta=np.array([skin.data.shape_keys.key_blocks['Open'].data[i].co-skin.data.vertices[i].co for i in bi])
    middle=np.column_stack([np.interp(t_ang,b_ang,np.r_[v,v[0]]) for v in delta.T])
    shape=join.shape_key_add(name='Open')
    motion=np.vstack([delta,*[(1.-r)*middle for r in ratios],np.zeros_like(top)])
    shape.data.foreach_set('co',(vs+motion).astype('f').ravel())
    shape.value=0.
    # Keep NeckJoin un-subdivided so its custom split normals and exact seam
    # vertices remain 100% airtight against HeadPR5 and Dermis.
    if not exporting:
        for mod in skin.modifiers:
            if mod.type=='SUBSURF':
                mod.boundary_smooth='PRESERVE_CORNERS'
        crease=skin.data.attributes.new('crease_edge','FLOAT','EDGE')
        boundary=set(bi)
        for edge in skin.data.edges:
            if all(i in boundary for i in edge.vertices): crease.data[edge.index].value=1
    print('ZIP',role,n,m,top.min(0),top.max(0),flush=True)
