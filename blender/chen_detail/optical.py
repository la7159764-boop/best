"""Clear pantos frames, brow and lid detail."""
from surface import *
from numpy import sin,cos,pi
def sp(v,k):return np.sign(v)*np.abs(v)**k
def path(points,n=42):
    pts=np.array(points)
    from mathutils import Vector
    from mathutils.geometry import interpolate_bezier
    result=[]
    T=np.gradient(pts,axis=0)
    for i,(s,t) in enumerate(zip(pts[:-1],pts[1:])):
        q=interpolate_bezier(Vector(s),Vector(s+T[i]/3),Vector(t-T[i+1]/3),Vector(t),max(4,int(n/(len(pts)-1)))+1)
        result.extend(q[:-1])
    return np.vstack([np.asarray(result),pts[-1]])
def frame():
    col='02  眼镜 · 透明醋酸纤维'
    ivory=Graph('镜框 / 晶透微暖板材')
    b=ivory.bs(lin([.986,.972,.955]),.042,spec=.52,coat=.46)
    b.inputs['IOR'].default_value=1.492
    b.inputs['Transmission Weight'].default_value=.935
    b.inputs['Coat Roughness'].default_value=.035
    lens=corneal_surface()
    lens.name='镜片 / 低反射膜'
    gloss=next(n for n in lens.node_tree.nodes if n.bl_idname=='ShaderNodeBsdfAnisotropic')
    gloss.inputs[0].default_value=(.145,.205,.235,1)
    gloss.inputs['Roughness'].default_value=.045
    pin=material('铰链 / 银灰钛',[.84,.82,.78],r=.19,spec=.62,metal=.94,coat=.12)
    tip=material('耳套 / 晶透浅茶',[.86,.82,.76],r=.12,coat=.28)
    next(n for n in tip.node_tree.nodes if n.bl_idname=='ShaderNodeBsdfPrincipled').inputs['Transmission Weight'].default_value=.62
    def coords(x,y,z):
        x=x+5.76
        return np.stack([x,y,134.6-.00279*(x-5.76)**2+.088*(x-5.76)-.048*(1475.-y)+z],-1)
    for s in [-1,1]:
        tag='R' if s==1 else 'L'
        def contour(a):
            x=32.967+26.411*sp(cos(a),.837)+1.108*sin(a)
            y=1474.815+20.693*sp(sin(a),.878)+1.54*cos(a)+.412*sin(2*a)
            return x*s,y
        t,theta=np.meshgrid(np.arange(160)*2*pi/160,np.arange(18)*2*pi/18,indexing='ij')
        x,y=contour(t)
        # Slightly fuller clear acetate rim matching the reference glasses, flaring smoothly into the endpiece lug.
        lug_flare=.68*np.exp(-((t-.38)/.22)**2)
        w=1.22+.48*sp(np.sin(t)+.15,1.0)+.24*np.maximum(cos(t),0)**6+lug_flare
        rho=sp(np.cos(theta),.62)*w
        z=sp(np.sin(theta),.72)*2.18
        P=coords(x+rho*cos(t)*s,y+rho*sin(t),z)
        P=np.concatenate([P,P[:1]],0)
        mesh('Pantos · milled bevel '+tag,P,grid(len(P),18,True,flip=s<0),ivory.mat,col,1)
        t,alpha=np.meshgrid(np.arange(132)*2*pi/132,np.linspace(.0002,1.,22))
        a,c=contour(t)
        X=s*32.967+alpha*(a-s*32.967);Y=1474.815+alpha*(c-1474.815)
        Z=1.054*(1-alpha*alpha)
        glass=mesh('Lens · AR '+tag,coords(X,Y,Z),grid(len(X),132,True,flip=s>0),lens,col,1)
        glass.visible_shadow=False
        # Smooth flat-beveled acetate endpiece lug (replaces the old bulbous ellipsoid) flowing directly into the temple.
        point=coords(*contour(.38),.0)
        lug_u,lug_th=np.meshgrid(np.linspace(0.,1.,14),np.arange(16)*2*pi/16,indexing='ij')
        lx=s*(58.2+9.8*lug_u)
        ly=1484.2+3.6*lug_u-.4*lug_u**2
        lz=.0-2.6*lug_u**1.6
        lw=2.65*(1.-.38*lug_u)
        lt=1.95*(1.-.18*lug_u)
        Lpos=coords(lx,ly+sp(np.sin(lug_th),.65)*lw,lz+sp(np.cos(lug_th),.65)*lt)
        mesh('Joint '+tag,Lpos,grid(len(Lpos),16,True,flip=s<0),ivory.mat,col,1)
        # Subtle embedded metallic hinge barrel + tiny flush pins inside the clear endpiece.
        hinge_c=coords(s*64.2,1486.6,-1.15)
        for j in (-1,1):
            ellipsoid('Rivet '+tag,hinge_c+[j*.78,.05,.65],[.34,.34,.18],pin,col,14,8)
        # Slender clear acetate temple with subtle inner metal core wire.
        track=path([coords(s*63.5,1486.4,-1.05),coords(s*68.2,1487.4,-2.4),
              [7+s*70.2,1487.6,112.+4*s],[9+s*73.5,1486.8,89.+3*s],[12+s*76.5,1483.8,45.],
              [13+s*79.5,1480.,23.5],[13+s*79.5,1468.6,1.95],[13+s*77.5,1452.6,-8.35]],88)
        tubes('Temple · acetate '+tag,[track],1.62,ivory.mat,col)
        tubes('Temple · core '+tag,[track[4:64]],.44,pin,col)
        tubes('Ear pad '+tag,[track[62:]],1.64,tip,col)
        # Integrated clear acetate nose pads sculpted flush against the inner rim (no floating metal rods).
        pad_c=coords(s*8.45,1472.2,-3.35)
        ellipsoid('Bridge pad '+tag,pad_c,[1.55,5.2,2.85],ivory.mat,col,26,16)
        support=path([coords(s*7.5,1478.2,-.6),coords(s*8.2,1474.6,-1.9),coords(s*8.45,1472.2,-3.1)],18)
        tubes('Nose support '+tag,[support],.82,ivory.mat,col)
    bridge=np.array([coords(t*7.65,1482.6+2.25*(1-t*t),1.35*(1-t*t))for t in np.linspace(-1,1,44)])
    tubes('Bridge · keyhole',[bridge],1.34,ivory.mat,col)
    tubes('Bridge · inner bevel',[bridge-[0.,2.15,.35]],.62,ivory.mat,col)
def build(d):
    frame()
    col='03  睫毛与眉毛'
    lashmat=hair_material('睫毛 / 暖深棕',.861,.316,.48)
    browmat=hair_material('眉毛 / 褐黑',.765,.36,.457)
    v=d['v'];t=d['tags'];q=d['q']
    ed=np.intersect1d(q[t==0],q[t==7])
    rng=np.random.default_rng(2141)
    for s in [-1,1]:
        points=v[ed[(v[ed,0]-6)*s>0]]
        center=points.mean(0)
        for upper in [True,False]:
            take=points[(points[:,1]>center[1])==upper]
            take=take[np.argsort(take[:,0]*s)]
            u=np.linspace(0,1,16)[None,:]
            count=103 if upper else 61
            dist=np.linspace(.052,.975,count)+rng.normal(0,.004,count)
            arc=np.linalg.norm(np.diff(take,axis=0),axis=1).cumsum()
            arc=np.r_[0,arc/arc[-1]]
            P=np.column_stack([np.interp(dist,arc,take[:,k])for k in range(3)])
            P[:,2]+=.627;P[:,1]+=.191 if upper else -.11
            length=rng.uniform(.72,1.02,count)*np.maximum(np.sin(dist*2.55),0.)**.58*(7.4 if upper else 3.7)
            length=length[:,None]
            dx=(dist[:,None]-.203+.105*rng.normal(size=(count,1)))*s*length*u*.58
            dy=length*(u**1.65*.88-.05*u) if upper else -.56*u*length
            dz=length*(1.18*u-.42*u**2)
            paths=P[:,None,:]+np.stack([dx,dy,dz],-1)
            radii=rng.uniform(.042,.072,(count,1))*(1.-.96*u**1.12)
            curves('顶睫毛' if upper else '下睫毛',paths,radii,lashmat,col)
        # Fine soft brow hairs hugging the anatomical arch without stray floating bristles.
        count=420
        t0=rng.uniform(.02,.94,count)
        x=6+s*(12.4+42.8*t0);y=1500.6+5.6*np.sin(t0*2.65)-3.1*t0**5
        y+=rng.normal(0,1.25,count)
        along=np.column_stack([x,y])
        face=np.unique(q[t==0]);fp=v[face]
        fp=fp[(fp[:,2]>60)&(fp[:,1]>1485)&(fp[:,1]<1530)]
        def surf(x,y):
            d2=np.square(x[...,None]-fp[:,0])+np.square(y[...,None]-fp[:,1])
            w=np.exp(-d2/24.)
            return (w@fp[:,2])/(1e-7+w.sum(-1))
        u=np.linspace(0,1,8)[None,:]
        x=x[:,None]+s*u*rng.uniform(2.6,4.8,(count,1))*(.48+.46*t0[:,None])
        y=y[:,None]+u*rng.uniform(1.8,3.2,(count,1))*(1.-t0[:,None]*1.32)-.72*u**2
        z=surf(x,y)+.42+.22*np.sin(u*pi)
        curve=np.stack([x,y,z],-1)
        curves('眉弓 · 单根毛发',curve,rng.uniform(.020,.042,(count,1))*(1-.94*u),browmat,col)
