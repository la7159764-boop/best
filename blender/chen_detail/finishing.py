"""Hand posing, continuous twill trousers, suede penny loafers. Units are mm."""
from tailor import *
from surface import *
def mix(a,b,t):
    return np.asarray(a)*(1.-t[...,None])+np.asarray(b)*t[...,None]
def flesh():
    # Multi-scale dermal shader for hands and ankles: visible fine skin cell network, knuckle creases, roughness variation & SSS.
    g=Graph('手部 · 皮纹与指节血色')
    vec=g.node('TexCoord',-1260,-146).outputs['Object']
    c=g.attrib('Dermis',-795,586)
    pores=g.node('TexVoronoi',-1020,-560,'皮丘微网');g.link(vec,pores,0)
    pores.feature='DISTANCE_TO_EDGE';pores.inputs['Scale'].default_value=920.
    p_ramp=g.ramp(pores.outputs[0],[(0.,(.15,.15,.15,1)),(.14,(.65,.65,.65,1)),(.48,(.95,.95,.95,1))],-740,-560)
    micro=g.noise(vec,1950,-664,-310,3.4)
    fine_crease=g.noise(vec,360,-753,-90,4.5)
    n=g.noise(vec,42.,-753,110,4.)
    pigment=g.ramp(n,[(.18,(.84,.77,.75,1)),(.84,(1.10,1.04,1.01,1))],-416,120)
    tone=g.mix(c,pigment,.46,66,531,'MULTIPLY')
    h_micro=g.mix(p_ramp,micro,.38,-420,-420)
    b1=g.bump(fine_crease,.00032,.22,-243,-180)
    b=g.bump(h_micro,.00018,.54,86,-142,b1)
    r_var=g.op(g.op(n,.24,'MULTIPLY',-320,250),.32,'ADD',-80,250)
    bs=g.bs(tone,r_var,sub=.28,scale=.00135,spec=.29,coat=.045,bump=b)
    bs.inputs['Coat Roughness'].default_value=.24
    return g.mat
def nail_shader():
    # Procedural keratin plate: subtle pale lunula at base, translucent pink nail bed, milky free edge & fine ridges.
    g=Graph('半透明指甲板')
    uv=g.node('UVMap',-1180,320);uv.uv_map='Cut'
    sep=g.node('SeparateXYZ',-960,320);g.link(uv.outputs[0],sep,0)
    # Cut UV y runs along nail length (~0..0.011 m from tip to cuticle); normalize to 0..1
    t_len=g.op(sep.outputs['Y'],105.,'MULTIPLY',-740,380)
    col=g.ramp(t_len,[(0.0,lin([.94,.89,.84])),(.14,lin([.91,.74,.69])),(.74,lin([.88,.66,.61])),(.88,lin([.93,.82,.77])),(1.0,lin([.90,.75,.70]))],-460,420)
    ridge=g.node('TexWave',-740,-120);ridge.wave_type='BANDS';ridge.bands_direction='X'
    g.link(uv.outputs[0],ridge,0);ridge.inputs['Scale'].default_value=1400.;ridge.inputs['Distortion'].default_value=.35
    b=g.bump(ridge.outputs[0],.000045,.16,-220,-120)
    bs=g.bs(col,.22,spec=.44,sub=.24,scale=.00065,coat=.42,bump=b)
    bs.inputs['Coat Roughness'].default_value=.12
    return g.mat
def hands():
    base=np.load(HERE/'palms.npz')
    flesh_mat=flesh()
    keratin=nail_shader()
    for side in [-1,1]:
        P=base['P'].copy();Q=base['Q'].copy();J=base['j']
        # Give distal joints a relaxed, fleshy oval rather than a pinched profile.
        for f in range(1,5):
            tail=J[f,-1];d0=J[f,-2]-tail;d0/=np.linalg.norm(d0)
            dif=P-tail;dist=dif@d0;off=dif-dist[:,None]*d0
            factor=smooth((22-dist)/12.)*smooth((10.-np.linalg.norm(off,axis=1))/3.4)*smooth((dist+4.5)/3.8)
            P+=off*factor[:,None]*[.28,.14,.10]
            P[:,1]-=.42*factor
        x,y,z=P.T.copy()
        # Keep the thumb opposed and let the heavy middle fingers curl inward gracefully.
        wrist=smooth((y+36.)/34.)
        xx=x*1.12+.15*z+2.0+4.8*smooth((-y-31)/49.)+2.5*bell(y+64,29)
        xx+=2.9*bell(y+109,19)*smooth((z+15)/24)
        zz=z*.886-.32*x
        xx+=wrist*3.8
        X=4.5+side*(205.+xx)
        Y=801.+y*.912-12.5*bell(z-67.,13.)*smooth((-y-36)/32)
        Z=12.4+zz-.08*y
        V=xyz(X,Y,Z)
        # Separate each fingertip cleanly so fingers never look fused or bloated.
        V[:,0]+=side*3.8*bell(z-44,8.5)*smooth((-y-81)/54.)
        V[:,2]-=3.6*bell(z+32,7.9)*smooth((-y-68)/45.)
        if side<0:Q=Q[:,::-1]
        hand=mesh('掌指 · '+('左' if side>0 else '右'),V,Q,flesh_mat,'08  手与指甲',2)
        hand['source']='MakeHuman CC0 base hand topology, fitted and reposed'
        a=np.clip((x+11.)/20.,0.,1.)
        # Natural East Asian warm-peach hand skin calibrated to face tone with realistic knuckle/fingertip blush.
        hot=bell(y+87,8)+.68*bell(y+111.,5.5)+.52*bell(y+139.,6.8)
        col=mix([.805,.608,.502],[.768,.558,.462],.30+.28*a)
        col=mix(col,[.795,.485,.435],np.clip(.52*hot+.44*bell(y+152,9.5),0,1))
        col=mix(col,[.725,.518,.428],.32*wrist)
        # Subtle dorsal tendon/vein cool-warm modulation on the back of the hand.
        dorsal=smooth((x-2.)/8.)*bell(y+52,24.)
        col=mix(col,[.755,.572,.486],.22*dorsal)
        normals=np.zeros_like(P)
        points=V[Q];ns=np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0])
        for j in range(4):np.add.at(normals,Q[:,j],ns)
        normals/=np.maximum(.00001,np.linalg.norm(normals,axis=1)[:,None])
        for j in range(5):
            tip=J[j,-1]
            delta=J[j,-2]-tip;delta=delta/np.linalg.norm(delta)
            offset=P-tip
            orient=np.array([.68,0,.74]) if j==0 else np.array([1.,.0,-.077])
            width=np.cross(delta,orient)
            width/=np.linalg.norm(width)
            span=offset@width
            nail=smooth((4.9-np.abs(span))/.9)*smooth(((offset@delta)-1.35)/.95)*smooth((12.0-offset@delta)/1.35)
            nail*=smooth(((offset@orient)-.65)/2.6)
            nail*=smooth((16-np.linalg.norm(offset,axis=1))/3.)
            # Compress and blush over the distal interphalangeal crease.
            cut=bell((offset@delta)-20.1,1.05)*smooth((9.1-abs(span))/2.18)*smooth(((offset@orient)-.6)/2.)
            col=mix(col,[.68,.41,.33],.22*cut)
            col=mix(col,[.86,.64,.59],nail)
        point_color(hand.data,'Dermis',lin(col))
        # Cast against the subdivided fingertips. Each nail follows the curved bed.
        from mathutils.bvhtree import BVHTree
        tree=BVHTree.FromObject(hand,bpy.context.evaluated_depsgraph_get())
        for k in range(5):
            A=J[k,-1]
            direction=J[k,-2]-A;direction/=np.linalg.norm(direction)
            pi0=P-A
            sel=np.where((np.linalg.norm(pi0,axis=1)<15)&(pi0@direction>-1))[0]
            affine=np.linalg.lstsq(np.c_[P[sel],np.ones(len(sel))],V[sel],rcond=None)[0]
            expected=np.array([.55,0,.826]) if k==0 else np.array([1.,0.,-.07])
            across=np.cross(direction,expected);across/=np.linalg.norm(across)
            out=np.cross(across,direction)
            wn=out@affine[:3];wn/=np.linalg.norm(wn)
            ray=Vector(to_blender(wn)*1000.)
            u,t=np.meshgrid(np.linspace(-1,1,13),np.linspace(.0,1.,19))
            size=[3.95,3.30,3.48,3.25,2.78][k]
            s0=size*(.97-.30*(2*t-1)**4)*u
            h0=1.85+t*(9.2 if k!=4 else 7.7)+.72*u*u*(1-2.15*t)
            if k==0:h0+=1.05
            local=A+across*s0[...,None]+direction*h0[...,None]
            guess=local@affine[:3]+affine[3]
            result=[]
            for p,a0,b0 in zip(guess.reshape(-1,3),u.ravel(),t.ravel()):
                pos,n,_,_=tree.ray_cast(Vector(to_blender(p))+ray*.011,-ray,.019)
                if pos is None:break
                pos+=n*(.000055+.000145*(1.-a0*a0)*sin(b0*pi))
                result.append([pos.x*1000,pos.z*1000,-pos.y*1000])
            print('Measured nail',side,k,len(result),u.size,flush=True)
            if len(result)==u.size:
                panel('甲面 · '+str(k+1),np.array(result).reshape(*u.shape,3),keratin,1,'08  手与指甲',.055,flip=side<0)
def slacks():
    import sys as _sys
    _sys.path.insert(0, str(HERE.parent))
    from common_rig import woven_trouser_material
    mat=woven_trouser_material(Graph, lin, wave, 'chino_twill', '重磅卡其斜纹 · 11oz棉斜纹', [.645, .562, .465])
    thread=material('卡其明线 · 深沙色',[.565,.485,.392],.78)
    alt=material('袋嵌条 · 深卡其',[.540,.458,.368],.82)
    sim=dict(np.load(W/'cloth_sim_result.npz'))
    for side in [-1,1]:
        s=side;K='左裤管' if side<0 else '右裤管'
        V=sim['leg_L' if side<0 else 'leg_R'].copy()
        V[:,-1]=V[:,0]
        N=grid_normals(V)
        panel(K,V,mat,2,'07  九分裤 · 斜纹布',1.45,flip=s<0)
        for j in (2,4):
            chain=V[j]+N[j]*.78
            running('折边明线',[chain],thread,.20,2.85)
        patch=V[:,57:60,:]+N[:,57:60,:]*.72
        panel('斜纹 · 侧缝',patch,mat,1,'07  九分裤 · 斜纹布',thickness=.65,flip=s<0)
        running('侧缝压线',[patch[:,1]+N[:,58]*.58],alt,.20,3.1)
        # Slanted chino side-pocket welt opening & topstitching (adds authentic tailored trouser layering!)
        pk_rows=np.arange(142, 168)
        pk_c=np.clip((48 - (pk_rows - 142) * 0.45).astype(int), 28, 56)
        pk_pts=np.array([V[r_i, c_i] + N[r_i, c_i] * 1.15 for r_i, c_i in zip(pk_rows, pk_c)])
        running('斜插袋口明线',[pk_pts],thread,.22,2.8)
def canvas_mat(name='重磅帆布 · 奶油米白',base=(.882,.856,.804)):
    # 12oz heavy duck canvas: crisp orthogonal warp/weft yarn weave, natural unbleached cotton slub, seam AO & tactile sheen.
    g=Graph(name)
    obj=g.node('TexCoord',-1560,0)
    uv=g.node('UVMap',-1560,640);uv.uv_map='Cut'
    v=obj.outputs['Object']
    warp_y=wave(g,uv.outputs[0],380.,-1120,760,'X')
    weft_y=wave(g,uv.outputs[0],360.,-1120,560,'Y')
    weave=g.mix(warp_y,weft_y,.5,-840,660)
    slub=g.noise(v,95.,-1120,240,4.2)
    micro=g.noise(v,2600.,-1120,-260,3.6)
    crease=g.noise(v,32.,-1120,-40,3.8)
    ao=g.node('AmbientOcclusion',-760,1040)
    ao.samples=12;ao.inputs['Distance'].default_value=.018
    ao_fac=g.ramp(ao.outputs['AO'],[(.18,(.52,.49,.45,1)),(.88,(1.,1.,1.,1))],-480,1040)
    tone_var=g.ramp(slub,[(.16,lin(np.array(base)*.90)),(.84,lin(np.array(base)*1.06))],-680,320)
    yarn_col=g.ramp(weave,[(.10,(.82,.81,.79,1)),(.88,(1.10,1.095,1.09,1))],-460,520)
    c1=g.mix(tone_var,yarn_col,.56,-140,480,'MULTIPLY')
    color=g.mix(c1,ao_fac,.78,160,560,'MULTIPLY')
    r_mix=g.mix(weave,crease,.45,-340,-80)
    rough=g.op(g.op(r_mix,.28,'MULTIPLY',-110,-80),.58,'ADD',110,-80)
    b_src=g.mix(weave,micro,.32,-380,-340)
    b1=g.bump(crease,.00048,.24,-180,-420)
    b2=g.bump(b_src,.00038,.78,100,-320,b1)
    bs=g.bs(color,rough,spec=.38,coat=.04,sheen=.72,bump=b2)
    bs.inputs['Sheen Roughness'].default_value=.48
    bs.inputs['Sheen Tint'].default_value=(1.,.97,.92,1.)
    g.mat.diffuse_color=lin(base)
    return g.mat
def shoelace_mat():
    # Flat woven cotton shoelace with unmistakable herringbone twill diagonal ribbing & soft cotton fuzz.
    g=Graph('扁平棉鞋带 · 人字纹')
    uv=g.node('UVMap',-1400,400);uv.uv_map='Cut'
    obj=g.node('TexCoord',-1400,-120).outputs['Object']
    rot1=g.node('VectorRotate',-1060,540);rot1.rotation_type='AXIS_ANGLE'
    g.link(uv.outputs[0],rot1,0);rot1.inputs['Axis'].default_value=(0.,0.,1.);rot1.inputs['Angle'].default_value=.62
    rot2=g.node('VectorRotate',-1060,340);rot2.rotation_type='AXIS_ANGLE'
    g.link(uv.outputs[0],rot2,0);rot2.inputs['Axis'].default_value=(0.,0.,1.);rot2.inputs['Angle'].default_value=-.62
    w1=wave(g,rot1.outputs[0],480.,-760,540,'X')
    w2=wave(g,rot2.outputs[0],480.,-760,340,'X')
    herring=g.mix(w1,w2,.5,-480,440)
    fuzz=g.noise(obj,2200.,-760,-180,3.8)
    ao=g.node('AmbientOcclusion',-680,820);ao.samples=10;ao.inputs['Distance'].default_value=.012
    ao_fac=g.ramp(ao.outputs['AO'],[(.16,(.56,.53,.49,1)),(.86,(1.,1.,1.,1))],-400,820)
    col0=g.ramp(herring,[(.12,lin([.84,.81,.74])),(.86,lin([.975,.96,.92]))],-220,460)
    col=g.mix(col0,ao_fac,.76,120,540,'MULTIPLY')
    b_src=g.mix(herring,fuzz,.26,-320,-180)
    b=g.bump(b_src,.00032,.72,100,-180)
    bs=g.bs(col,.74,spec=.34,sheen=.80,bump=b)
    bs.inputs['Sheen Roughness'].default_value=.45
    return g.mat
def rubber_mat(name,base,rough_lo=.32,rough_hi=.50,pebble=1800.):
    # Vulcanized sneaker foxing / toe cap / gum rubber with realistic fine mold-pebble grain & subtle specular sheen.
    g=Graph(name)
    v=g.node('TexCoord',-1260,0).outputs['Object']
    fine=g.noise(v,pebble,-840,-220,4.0)
    scuff=g.noise(v,28.,-840,260,3.6)
    ao=g.node('AmbientOcclusion',-660,720);ao.samples=10;ao.inputs['Distance'].default_value=.016
    ao_fac=g.ramp(ao.outputs['AO'],[(.18,(.55,.53,.50,1)),(.88,(1.,1.,1.,1))],-380,720)
    c0=g.ramp(scuff,[(.15,lin(np.array(base)*.93)),(.85,lin(np.array(base)*1.04))],-420,280)
    col=g.mix(c0,ao_fac,.72,120,420,'MULTIPLY')
    rough=g.op(g.op(scuff,rough_hi-rough_lo,'MULTIPLY',-240,0),rough_lo,'ADD',40,0)
    b1=g.bump(scuff,.00018,.18,-240,-240)
    b=g.bump(fine,.00016,.48,100,-220,b1)
    bs=g.bs(col,rough,spec=.48,coat=.10,bump=b)
    bs.inputs['Coat Roughness'].default_value=.32
    g.mat.diffuse_color=lin(base)
    return g.mat
def suede():
    # Warm sand/caramel brushed suede accent for the canvas sneaker heel counter & rear tab.
    g=Graph('焦糖麂皮 · 后跟拼片')
    coord=g.node('TexCoord',-1260,-25).outputs['Object']
    nap_sweep=g.noise(coord,42.,-860,440,4.2)
    med_nap=g.noise(coord,1200.,-860,-40,4.5)
    fine_nap=g.noise(coord,3200.,-860,-320,3.2)
    ao=g.node('AmbientOcclusion',-620,860);ao.samples=10;ao.inputs['Distance'].default_value=.015
    ao_fac=g.ramp(ao.outputs['AO'],[(.18,(.50,.45,.40,1)),(.88,(1.,1.,1.,1))],-340,860)
    v=g.ramp(nap_sweep,[(.15,lin([.56,.44,.32])),(.85,lin([.73,.60,.46]))],-440,514)
    w=g.ramp(med_nap,[(.14,(.72,.70,.68,1)),(.86,(1.20,1.17,1.14,1))],-360,88)
    base_c=g.mix(v,w,.58,-40,490,'MULTIPLY')
    c=g.mix(base_c,ao_fac,.78,210,560,'MULTIPLY')
    r_nap=g.mix(nap_sweep,med_nap,.45,-340,-160)
    rough=g.op(g.op(r_nap,.30,'MULTIPLY',-110,-160),.60,'ADD',110,-160)
    h_mix=g.mix(med_nap,fine_nap,.48,-260,-340)
    bump=g.bump(h_mix,.00024,.68,80,-320)
    bs=g.bs(c,rough,spec=.34,coat=.05,sheen=.82,bump=bump)
    bs.inputs['Sheen Roughness'].default_value=.44
    bs.inputs['Sheen Tint'].default_value=(.98,.92,.84,1.)
    return g.mat
def flat_ribbon(name,pts,up_vecs,width,thick,mat,col,n_ring=14):
    """Build a true 3D flat woven shoelace ribbon with clean length/width UVs (never thin round cylinders)."""
    P=np.asarray(pts,float)
    U_in=np.broadcast_to(np.asarray(up_vecs,float),P.shape).copy()
    M=len(P)
    T=np.gradient(P,axis=0)
    T/=np.maximum(np.linalg.norm(T,axis=-1,keepdims=True),1e-8)
    B=np.cross(T,U_in)
    b_norm=np.linalg.norm(B,axis=-1,keepdims=True)
    # Fallback if tangent parallel to up
    bad=(b_norm[:,0]<1e-4)
    if np.any(bad):
        B[bad]=np.cross(T[bad],[1.,0.,0.])
        b_norm=np.linalg.norm(B,axis=-1,keepdims=True)
    B/=np.maximum(b_norm,1e-8)
    U=np.cross(B,T)
    U/=np.maximum(np.linalg.norm(U,axis=-1,keepdims=True),1e-8)
    th=np.linspace(0.,2.*pi,n_ring+1)
    # Super-ellipse cross-section: flat top/bottom with softly rounded cotton ribbon edges
    cx=.5*width*sp(cos(th),.72)
    cy=.5*thick*sp(sin(th),.78)
    V=P[:,None,:]+B[:,None,:]*cx[None,:,None]+U[:,None,:]*cy[None,:,None]
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]
    uv=xyz(np.broadcast_to(arc[:,None],(M,n_ring+1)),np.broadcast_to((th/(2.*pi)*width*2.)[None,:],(M,n_ring+1)))
    return panel(name,V,mat,1,col,thickness=0.,uv=uv)
def metal_eyelet(name,center,normal,r_outer,r_inner,height,mat_metal,mat_hole,col):
    """Build a genuine 3D beveled brushed-metal eyelet grommet + recessed dark inner hole."""
    n=np.asarray(normal,float);n/=np.maximum(np.linalg.norm(n),1e-8)
    ref=np.array([0.,0.,1.]) if abs(n[2])<.85 else np.array([1.,0.,0.])
    e1=np.cross(n,ref);e1/=np.linalg.norm(e1)
    e2=np.cross(n,e1)
    # Torus/flanged grommet cross-section
    th,ph=np.meshgrid(np.linspace(0.,2.*pi,25),np.linspace(0.,2.*pi,13))
    rm=.5*(r_outer+r_inner);rr=.5*(r_outer-r_inner)
    rad=rm+rr*cos(ph)
    zz=.35*height+.65*height*sin(ph)
    V=center+(e1*(rad*cos(th))[...,None]+e2*(rad*sin(th))[...,None]+n*zz[...,None])
    panel(name,V,mat_metal,1,col,thickness=0.)
    # Recessed dark punched grommet hole
    th_h,r_h=np.meshgrid(np.linspace(0.,2.*pi,19),np.array([.001,1.0]))
    Vh=center+(e1*(r_inner*.98*r_h*cos(th_h))[...,None]+e2*(r_inner*.98*r_h*sin(th_h))[...,None]-n*(.15*height))
    panel(name+'·孔',Vh,mat_hole,0,col,thickness=0.)
def shoes():
    # Trendy low-top vulcanized duck canvas sneakers: 12oz cream canvas upper, caramel suede heel tab,
    # vulcanized milk-white foxing tape + textured toe bumper + espresso pinstripe + honey gum outsole,
    # independent padded tongue with retro woven label, 24 beveled brushed-metal eyelets + medial vents,
    # and 3D flat-ribbon herringbone woven cotton shoelaces criss-crossed through every eyelet with sculpted 3D bow & aglets.
    canvas=canvas_mat('重磅帆布 · 奶油米白',(.885,.860,.808))
    canvas_trim=canvas_mat('帆布滚边 · 暖米白',(.858,.830,.776))
    suede_heel=suede()
    foxing=rubber_mat('硫化橡胶 · 奶白围边',(.935,.922,.888),.30,.46,1950.)
    stripe=rubber_mat('围边细条 · 焦糖棕',(.24,.165,.118),.34,.48,1400.)
    gum=rubber_mat('生胶大底 · 蜂蜜棕',(.40,.255,.142),.44,.58,1200.)
    lace_m=shoelace_mat()
    eyelet_m=material('拉丝银金属鞋眼',[.76,.75,.72],.24,metal=.92,spec=.62)
    aglet_m=material('鞋带金属箍',[.74,.72,.68],.22,metal=.88,spec=.60)
    hole_m=material('鞋眼暗孔',[.06,.05,.045],.88)
    lining=material('帆布内衬 · 燕麦深棕',[.24,.19,.15],.82)
    stitch_m=material('帆布双明线 · 本白',(.94,.915,.865),.66,spec=.30,sheen=.42)
    label_bg=material('鞋舌织唛底布',[.18,.15,.13],.78)
    label_txt=material('鞋舌织唛金线',[.88,.80,.64],.48,spec=.40)
    derm=flesh()
    col='09  潮流帆布鞋 · 硫化底'

    for s in [-1,1]:
        offset=-86.7 if s<0 else 91.4
        a_yaw=.094*s
        ca,sa=cos(a_yaw),sin(a_yaw)
        def local(x,y,z):
            return xyz(offset+x*ca+z*sa,y,z*ca-x*sa)
        def local_vec(vx,vy,vz):
            return xyz(vx*ca+vz*sa,vy,vz*ca-vx*sa)

        def last_section(z):
            # Classic retro low-top vulcanized sneaker last: fuller rounded toe box, crisp silhouette, flat ground-hugging sole.
            return spline([
                [-52,.001,21.0,68.],[-48,16.5,20.8,71.],[-38,26.5,20.6,72.],[-20,31.2,20.5,69.],
                [0,33.0,20.5,65.],[22,34.8,20.5,67.],[46,36.5,20.5,73.],[72,39.0,20.5,69.],
                [98,42.0,20.5,61.],[124,44.2,20.5,53.],[148,43.8,20.8,46.5],[166,41.2,21.2,42.5],
                [179,35.8,21.8,38.5],[188,26.5,22.5,33.5],[193,14.0,23.2,27.5],[195.5,.001,23.6,22.0]
            ],z)

        def upper_pt(u,z,lift=0.):
            w,h,t=last_section(z)
            # Anatomical slight inward toe taper
            xc=w*sp(sin(u),.84)-s*2.4*bell(z-162.,36.)
            # Higher, fuller sneaker vamp & instep dome
            hh=h+(t-h)*np.maximum(0.,cos(u))**(.52+.16*bell(z-65.,68.))
            # Subtle natural canvas creases across forefoot flex zone
            flex=bell(z-136.+s*3.0*sin(u),10.5)*np.maximum(0.,cos(u))**1.3
            hh+=flex*(.45*sin((z-132.)*.52))
            if np.any(lift):
                xc+=lift*sin(u)
                hh+=lift*np.maximum(0.,cos(u))
            return local(xc,hh,z)

        def upper_nrm(u,z):
            du=1e-2;dz=.5
            pu=upper_pt(u+du,z)-upper_pt(u-du,z)
            pz=upper_pt(u,z+dz)-upper_pt(u,z-dz)
            n=np.cross(pu,pz)
            # Ensure outward normal (positive Y on top)
            n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-8)
            if np.mean(n[...,1])<0:n=-n
            return n

        # 1. Heavy 12oz Duck Canvas Upper (sculpted ankle collar dip + clean lace throat U-cutout)
        b_g,u_g=np.meshgrid(np.linspace(-pi/2,pi/2,95),np.linspace(0.,1.,136))
        z_g=-52.+u_g*247.5
        w_g,h_g,t_g=last_section(z_g)
        V_up=upper_pt(b_g,z_g)
        # Sculpt classic low-top collar dip around ankle bone (sides around z=6..28) while keeping rear Achilles tall (~72mm)
        collar_dip=bell((z_g-12.)/32.,1.15)*smooth((np.abs(b_g)-.35)/.45)
        V_up[:,:,1]-=collar_dip*11.5
        # Smoothly close front toe tip into foxing
        V_up[-1,:,1]=h_g[-1,:]+(t_g[-1,:]-h_g[-1,:])*np.maximum(0.,cos(b_g[-1,:]))**.60-1.2
        panel('帆布鞋帮',V_up,canvas,2,col,1.15,flip=False)

        # 2. Classic Vulcanized Rubber Shell Toe Cap (smooth domed off-white cap toe meeting foxing cleanly with zero dimples)
        bt,ut=np.meshgrid(np.linspace(-pi/2,pi/2,73),np.linspace(0.,1.,34))
        z_cap0=146.+9.0*cos(bt)**1.4
        zt=z_cap0+ut*(195.5-z_cap0)
        V_cap=upper_pt(bt,zt,lift=1.25*smooth(ut/.14)+.30)
        # Keep front toe lip resting cleanly into the vulcanized foxing rim (no front dip dimples)
        V_cap[-1,:,1]=np.maximum(V_cap[-1,:,1],21.4)
        V_cap[-2,:,1]=np.maximum(V_cap[-2,:,1],22.2)
        panel('橡胶贝壳鞋头',V_cap,foxing,2,col,.65,flip=False)
        tubes('鞋头包边线',[upper_pt(bt[0],z_cap0[0],lift=1.35)],.52,foxing,col)

        # 3. Vulcanized Rubber Foxing Tape + Smoothly Ribbed Toe Bumper + Recessed Espresso Pinstripe + Honey Gum Outsole
        th=np.linspace(0.,2.*pi,201)
        ZZ=-52.+123.75*(1.-cos(th))
        ww,hh,_=last_section(ZZ)
        # Smooth continuous perimeter without discontinuous sign flip at front toe tip (th=pi)
        X_perim=ww*np.tanh(sin(th)*36.)-s*2.4*bell(ZZ-162.,36.)
        floor_y=2.2*smooth((ZZ-166.)/32.)
        # 3a. Honey Gum Rubber Outsole (y = floor_y .. 6.2 mm) with subtle serrated grip lugs
        serr=.55*sin(th*46.)*smooth((ZZ-10.)/20.)*abs(sin(th))
        out_prof=[(0.,.001),(0.,.975),(.12,1.020),(.85,1.026),(1.,1.012)]
        yo=np.array([p[0]for p in out_prof])[:,None];so=np.array([p[1]for p in out_prof])[:,None]
        X_out=X_perim*(so+serr*.008*(yo>.05));Z_out=(ZZ-70.)*so+70.
        V_out=local(X_out,floor_y+(6.2-floor_y)*yo,Z_out)
        panel('生胶大底',V_out,gum,1,col,0.,flip=True)
        # 3b. Vulcanized Off-White Foxing Tape (y = 5.4 .. 23.0 mm) with clean beveled top rim flush against canvas
        fox_prof=[(0.,.995),(.08,1.032),(.22,1.040),(.78,1.038),(.92,1.024),(1.,.992)]
        yf=np.array([p[0]for p in fox_prof])[:,None];sf=np.array([p[1]for p in fox_prof])[:,None]
        # Smoothly textured ribbed toe bumper around front arc (using continuous sin(th), zero center seam!)
        bumper_mask=smooth((ZZ-148.)/14.)*smooth((yf-.12)/.16)*smooth((.84-yf)/.16)
        bumper_rib=.62*bumper_mask*(.5+.5*cos(th*68.))
        X_fox=X_perim*sf+sin(th)*bumper_rib*.55
        Z_fox=(ZZ-70.)*sf+70.+bumper_rib*np.maximum(0.,-cos(th))
        V_fox=local(X_fox,5.4+(23.0-5.4)*yf,Z_fox)
        panel('硫化橡胶围边',V_fox,foxing,1,col,0.,flip=True)
        # 3c. Signature Recessed Contrast Espresso Pinstripe seated cleanly 3.2 mm below top white foxing lip
        tubes('围边焦糖细条',[local(X_perim*1.040,18.6+1.8*smooth((ZZ-166.)/32.),(ZZ-70.)*1.040+70.)],.58,stripe,col)
        tubes('围边底滚条',[local(X_perim*1.038,6.6+1.8*smooth((ZZ-166.)/32.),(ZZ-70.)*1.038+70.)],.42,stripe,col)

        # 4. Rear Molded Heel License Plate (signature vulcanized sneaker heel badge)
        ux_p,uy_p=np.meshgrid(np.linspace(-1.,1.,19),np.linspace(0.,1.,11))
        z_plate=-52.8-1.4*(1.-ux_p**2)+.5*sin(uy_p*pi)
        x_plate=13.5*ux_p
        y_plate=7.8+11.2*uy_p
        panel('后跟标牌',local(x_plate,y_plate,z_plate),foxing,1,col,1.1,flip=False)
        tubes('后跟标牌细线',[local(np.linspace(-10.5,10.5,15),np.full(15,13.4),-54.4-1.2*(1.-np.linspace(-1,1,15)**2))],.45,stripe,col)

        # 5. Caramel Suede Heel Counter & Backstay Spine Strip (trendy multi-material contrast)
        bh,uh=np.meshgrid(np.linspace(-.52,.52,29),np.linspace(0.,1.,24))
        zh=-51.5+uh*26.5
        # Wrap around rear heel curve cleanly
        w_h,h_h,t_h=last_section(zh)
        xh=w_h*sp(sin(bh*pi),.84)
        yh=22.0+uh*(t_h-22.0)*smooth((.54-np.abs(bh))/.16)
        # Taper cleanly into vertical backstay strip up the Achilles
        ub_s,vb_s=np.meshgrid(np.linspace(-1.,1.,15),np.linspace(0.,1.,22))
        y_bs=21.5+vb_s*51.0
        w_bs=11.5-2.5*vb_s
        x_bs=w_bs*ub_s
        z_bs=-51.5+3.2*(ub_s**2)+3.8*vb_s-1.2*bell(vb_s-.5,.35)
        V_bs=local(x_bs,y_bs,z_bs)
        panel('后跟麂皮脊条',V_bs,suede_heel,1,col,1.25,flip=False)
        running('后跟麂皮双线',[V_bs[:,2]+local_vec(0,0,-1.1),V_bs[:,-3]+local_vec(0,0,-1.1)],stitch_m,.19,2.5)
        # Sleek low-profile woven suede heel pull-loop hugging the backstay cleanly
        tp=np.linspace(0.,pi,19)
        tab_pts=local(np.zeros_like(tp),69.5+4.8*sin(tp),-48.5-4.2*sin(tp)-1.2*cos(tp))
        tab_up=local_vec(np.zeros_like(tp),cos(tp),sin(tp))
        flat_ribbon('后跟提带',tab_pts,tab_up,8.8,1.35,suede_heel,col,10)

        # 6. Independent Padded Canvas Tongue + Woven Retro Tongue Patch Label
        ut_t,vt_t=np.meshgrid(np.linspace(-1.,1.,35),np.linspace(0.,1.,42))
        zt_t=142.-vt_t*108. # runs from base of eyestay (142) up to top of tongue (34)
        # Tongue width widens gracefully toward the top rounded tab
        w_t=16.5+9.5*smooth(vt_t/.72)-4.0*smooth((vt_t-.84)/.16)
        xt_t=w_t*ut_t-s*1.6*bell(zt_t-148.,32.)
        _,h_tt,t_tt=last_section(zt_t)
        # Arch smoothly over instep and flare slightly forward at the top above the 6th eyelet
        yt_t=t_tt-1.2+4.8*smooth((vt_t-.58)/.42)-4.2*(ut_t**2)*(1.-.35*smooth((vt_t-.75)/.25))
        # Rounded top arch of tongue
        zt_t=zt_t-4.5*(ut_t**2)*smooth((vt_t-.78)/.22)
        V_tongue=local(xt_t,yt_t,zt_t)
        panel('独立帆布鞋舌',V_tongue,canvas_trim,2,col,2.1,flip=False)
        tubes('鞋舌包边',[V_tongue[-1]+local_vec(0,.8,0)],1.05,canvas_trim,col)
        # Retro woven tongue label patch near top of tongue
        ul_p,vl_p=np.meshgrid(np.linspace(-.46,.46,15),np.linspace(.76,.93,11))
        zl_p=142.-vl_p*108.-3.2*(ul_p**2)
        wl_p=16.5+9.5*smooth(vl_p/.72)
        xl_p=wl_p*ul_p
        _,_,t_lp=last_section(zl_p)
        yl_p=t_lp+1.1+4.8*smooth((vl_p-.58)/.42)-4.2*(ul_p**2)
        V_lbl=local(xl_p,yl_p,zl_p)
        panel('鞋舌织唛标',V_lbl,label_bg,1,col,.55,flip=False)
        tubes('织唛装饰线',[V_lbl[3]+local_vec(0,.55,.25),V_lbl[6]+local_vec(0,.55,.25)],.38,label_txt,col)

        # 7. Raised Double-Stitched Canvas Eyestay Panels + Quarter Panel Contrast Stitching
        eye_z_list=[128.,114.,100.,86.,72.,58.]
        eye_pts={-1:[],1:[]}
        eye_nrms={-1:[],1:[]}
        for se in (-1,1):
            ue,ve=np.meshgrid(np.linspace(0.,1.,14),np.linspace(0.,1.,48))
            ze=142.-ve*92. # z from 142 back to 50
            # Inner edge hugs the tongue; outer edge extends 15.5 mm laterally onto the vamp
            b_in=se*(.22+.18*smooth(ve/.85))
            b_out=se*(.54+.14*smooth(ve/.85))
            be=b_in+(b_out-b_in)*ue
            Ve=upper_pt(be,ze,lift=1.45+0.45*sin(ue*pi))
            # Raise eyestay gracefully along the upper instep collar so it stays above tongue edges
            Ve[:,:,1]+=1.8*smooth((ve-.55)/.45)
            panel('帆布鞋眼片',Ve,canvas,2,col,1.2,flip=se<0)
            running('鞋眼片双明线',[Ve[:,-2]+local_vec(se*.45,.65,0),Ve[:,-4]+local_vec(se*.45,.65,0)],stitch_m,.19,2.4)
            # Classic curved side-quarter reinforcement topstitching sweeping down to the foxing
            vq=np.linspace(0.,1.,38)
            zq=114.-vq*68.
            bq=se*(.58+.78*vq**.82)
            Lq=upper_pt(bq,zq,lift=1.05)
            Lq2=upper_pt(bq+se*.045,zq-2.5,lift=1.05)
            running('侧帮弧形双明线',[Lq,Lq2],stitch_m,.20,2.5)

            # 8. 6 Beveled Brushed-Metal Eyelets per side (12 per shoe = 24 total!)
            for ze_i in eye_z_list:
                ve_i=(142.-ze_i)/92.
                be_i=se*(.36+.16*smooth(ve_i/.85))
                pe=upper_pt(np.array(be_i),np.array(ze_i),lift=2.15)
                pe[1]+=1.8*smooth((ve_i-.55)/.45)
                ne=upper_nrm(np.array(be_i),np.array(ze_i))
                metal_eyelet('金属鞋眼',pe,ne,3.35,1.85,1.35,eyelet_m,hole_m,col)
                eye_pts[se].append(pe)
                eye_nrms[se].append(ne)

        # 8b. Classic 2 Medial Arch Brushed-Metal Ventilation Grommets (on inner side of shoe)
        for zv in (76.,92.):
            bv=-s*1.26
            pv=upper_pt(np.array(bv),np.array(zv),lift=.85)
            nv=upper_nrm(np.array(bv),np.array(zv))
            metal_eyelet('透气金属孔',pv,nv,2.65,1.45,1.1,eyelet_m,hole_m,col)

        # 9. 3D Flat-Ribbon Herringbone Woven Cotton Shoelaces (criss-cross through every eyelet + 3D bow & aglets!)
        def tongue_surface_y(z_val):
            vv=np.clip((142.-z_val)/108.,0.,1.)
            _,_,tt=last_section(z_val)
            return float(tt-1.2+4.8*smooth((vv-.58)/.42))

        def make_lace_span(p0,n0,p1,n1,z_mid,arch_lift):
            # Smooth 3D cubic-like arch dipping cleanly INTO both metal eyelets and gliding cleanly over the tongue
            u_s=np.linspace(0.,1.,25)
            # Start/end tucked slightly into eyelet hole center
            a0=p0-n0*.35;a1=p1-n1*.35
            mid_y=tongue_surface_y(z_mid)+arch_lift
            mid_base=0.5*(a0+a1)
            mid_pt=mid_base.copy()
            mid_pt[1]=max(mid_base[1]+arch_lift*.45,mid_y)
            # Quadratic Bezier through elevated arch control point
            ctrl=2.0*mid_pt-0.5*(a0+a1)
            pts=((1.-u_s)**2)[:,None]*a0+(2.*(1.-u_s)*u_s)[:,None]*ctrl+(u_s**2)[:,None]*a1
            # Surface normal smoothly interpolated from n0 -> upward instep -> n1
            up_mid=local_vec(0.,.92,.38)
            ups=((1.-u_s)**2)[:,None]*n0+(2.*(1.-u_s)*u_s)[:,None]*up_mid+(u_s**2)[:,None]*n1
            ups/=np.maximum(np.linalg.norm(ups,axis=-1,keepdims=True),1e-8)
            return pts,ups

        # Bottom horizontal bar across pair 0
        p_bar,u_bar=make_lace_span(eye_pts[-1][0],eye_nrms[-1][0],eye_pts[1][0],eye_nrms[1][0],eye_z_list[0],2.6)
        flat_ribbon('鞋带 · 底横段',p_bar,u_bar,6.4,1.35,lace_m,col)
        # 5 criss-cross X pairs (0->1, 1->2, 2->3, 3->4, 4->5) with true alternating over/under crossing clearance!
        for k in range(5):
            zm=0.5*(eye_z_list[k]+eye_z_list[k+1])
            over_a=3.8 if (k%2==0) else 2.2
            over_b=2.2 if (k%2==0) else 3.8
            pa,ua=make_lace_span(eye_pts[-1][k],eye_nrms[-1][k],eye_pts[1][k+1],eye_nrms[1][k+1],zm,over_a)
            pb,ub=make_lace_span(eye_pts[1][k],eye_nrms[1][k],eye_pts[-1][k+1],eye_nrms[-1][k+1],zm,over_b)
            flat_ribbon('鞋带 · 交叉段A',pa,ua,6.4,1.35,lace_m,col)
            flat_ribbon('鞋带 · 交叉段B',pb,ub,6.4,1.35,lace_m,col)

        # 9b. Sculpted 3D Shoelace Bow, Central Knot, Draped Tails & Brushed-Metal Aglets at top pair (k=5, z=58)
        z_knot=55.5
        y_knot=tongue_surface_y(z_knot)+5.2
        P_knot=local(0.,y_knot,z_knot)
        N_knot=local_vec(0.,.86,.50)
        # Feeder strands from top eyelets (5) into the central knot
        for se in (-1,1):
            pf,uf=make_lace_span(eye_pts[se][5],eye_nrms[se][5],P_knot,N_knot,56.5,4.2)
            flat_ribbon('鞋带 · 结引段',pf,uf,6.2,1.35,lace_m,col)
        # Central wrapped knot (compact sculptural 3D ribbon collar)
        tk=np.linspace(0.,2.*pi,24)
        knot_pts=P_knot+local_vec(4.8*cos(tk),3.6*sin(tk)+1.2,3.4*cos(tk+.7))
        knot_up=local_vec(cos(tk),sin(tk),.35*np.ones_like(tk))
        flat_ribbon('鞋带 · 中心结',knot_pts,knot_up,7.2,2.4,lace_m,col,12)
        # Left & Right 3D asymmetric bow loops (ears) drooping gracefully under gravity
        for se in (-1,1):
            asym=1.05 if (se*s>0) else .96
            tl=np.linspace(0.,1.,35)
            ph_l=tl*2.*pi
            # Full soft sculptural bow ear curving outward & gently drooping forward/down over the vamp
            lx=se*(31.5*asym)*(sin(tl*pi)**.85)*(1.+.08*sin(ph_l))
            ly=6.2*sin(tl*pi)*cos(tl*pi-.25)-10.5*(sin(tl*pi)**1.65)-2.0*sin(ph_l)
            lz=2.5*sin(tl*pi)+12.5*sin(ph_l)*sin(tl*pi)+2.0*(se*s)*sin(tl*pi)
            loop_pts=P_knot+local_vec(lx,ly,lz)
            loop_up=local_vec(.34*se*sin(tl*pi),.74+.18*cos(ph_l),.54*cos(tl*pi-.35))
            flat_ribbon('鞋带 · 蝴蝶结耳',loop_pts,loop_up,6.5,1.38,lace_m,col)
            # Relaxed draped shoelace tail resting cleanly OVER the eyestay/vamp (guaranteed zero clipping!)
            tt_l=np.linspace(0.,1.,29)
            z_tl=z_knot+4.0+36.0*tt_l
            b_tl=se*(.12+.48*(tt_l**.85)+.06*sin(tt_l*pi)*asym)
            tail_pts=upper_pt(b_tl,z_tl,lift=4.8*(1.-.42*tt_l)+1.4*sin(tt_l*pi))
            tail_pts[0]=P_knot+local_vec(se*2.0,-1.0,2.0)
            tail_up=np.broadcast_to(local_vec(.42*se,.78,.45),tail_pts.shape)
            flat_ribbon('鞋带 · 垂尾',tail_pts[:-4],tail_up[:-4],6.2,1.32,lace_m,col)
            tubes('鞋带头箍',[tail_pts[-5:]],1.22,aglet_m,col)

        # 10. Sculpted Ankle & Inner Sneaker Collar Lining (clean, zero clipping!)
        a_an,y_an=np.meshgrid(np.arange(66)*2*pi/66,np.linspace(48,205,58))
        w_an,r_an,c_an=spline([[48,18.8,30.2,6],[66,21.5,33,6.0],[82,23.8,33.0,3.5],[96,23.2,29.5,1.],
                      [108,22.4,28.5,-1],[128,24.2,30.5,-4],[153,26.8,32.2,-5.6],[205,31.5,37.5,-8]],y_an)
        medial=bell(y_an-88.,12.)*bell(sin(a_an)+s*.92,.36)
        lateral=bell(y_an-79.,11.)*bell(sin(a_an)-s*.92,.36)
        achilles=bell(y_an-108.,26.)*bell(cos(a_an)+1.,.28)
        x_an=(w_an+2.1*medial+1.7*lateral)*sin(a_an)
        z_an=c_an+(r_an+1.6*achilles)*cos(a_an)
        ankles=local(x_an,y_an,z_an);ao=mesh('踝部',ankles,grid(*a_an.shape),derm,'08  手与指甲',2)
        tone=np.ones(ankles.shape)*[.785,.582,.478]
        tone*=1-.08*bell(y_an-82,14)[...,None]
        tone=mix(tone,[.815,.545,.465],.18*(medial+lateral))
        point_color(ao.data,'Dermis',lin(tone.reshape(-1,3)))

        # Rolled padded canvas collar & dark inner sneaker lining framing the ankle cleanly
        theta_c=np.linspace(0.,2.*pi,85)
        xf=25.5*sin(theta_c);zf=4.+39.5*cos(theta_c)
        wf,hf,tf=last_section(zf)
        uf=np.arcsin(np.clip(sp((xf+s*2.4*bell(zf-162.,36.))/np.maximum(wf,1e-3),1/.84),-1.,1.))
        edge=upper_pt(uf,zf)
        edge[:,1]-=bell((zf-12.)/32.,1.15)*smooth((np.abs(uf)-.35)/.45)*11.5
        edge[:,1]+=1.5
        tubes('鞋口内衬',[edge-[0,1.2,0]],1.35,lining,col)
        tubes('帆布包边鞋口',[edge+[0,.65,0]],1.25,canvas_trim,col)
        # Solid inner shoe throat fill collar (prevents any see-through gap when looking from above)
        ti_c,yi_c=np.meshgrid(np.linspace(0.,2.*pi,65),np.linspace(0.,1.,8))
        in_V=local((25.0*sin(ti_c))*(.92+.08*yi_c),38.+22.*yi_c,4.+(38.5*cos(ti_c))*(.92+.08*yi_c))
        panel('鞋内衬壁',in_V,lining,1,col,0.)
def build():
    for o in list(bpy.context.scene.objects):
        if o.name.startswith(('Hand.','Shoe.','Ankle.','Stitch.','Trousers.')):
            bpy.data.objects.remove(o,do_unlink=True)
    hands();slacks();shoes()
