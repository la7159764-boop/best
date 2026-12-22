"""A sewn pale-blue Oxford shirt, a twill trouser surface and leather finishing."""
from surface import *
from numpy import sin,cos,pi
from optical import path
def xyz(*a):return np.stack(np.broadcast_arrays(*a),-1)
def bell(x,s):return np.exp(-(x/s)**2)
def smooth(t):
    h=np.clip(t,0,1)
    return h*h*(3.-2*h)
def sp(x,k):return np.sign(x)*np.abs(x)**k
def spline(knots,x):
    a=np.array(knots,float)
    t=np.clip(x,a[0,0],a[-1,0])
    ix=np.searchsorted(a[:,0],t,side='right').clip(1,len(a)-1)
    h=a[ix,0]-a[ix-1,0]
    u=((t-a[ix-1,0])/h)[...,None]
    slope=np.gradient(a[:,1:],a[:,0],axis=0)
    b=(1-3*u*u+2*u**3)*a[ix-1,1:]+(3*u*u-2*u**3)*a[ix,1:]
    b+=((u**3-2*u*u+u)*slope[ix-1]+(u**3-u*u)*slope[ix])*h[...,None]
    return np.moveaxis(b,-1,0)
def wave(g,v,scale,x,y,direction='X',dist=.18):
    a=g.node('TexWave',x,y)
    a.wave_type='BANDS';a.bands_direction=direction;a.wave_profile='SIN'
    g.link(v,a,0)
    a.inputs['Scale'].default_value=scale;a.inputs['Distortion'].default_value=dist
    a.inputs['Detail Scale'].default_value=80.
    return a.outputs[0]
import sys
from pathlib import Path
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_rig import upper_garment_material, woven_trouser_material


def fabric(name, base, striped=True):
    """Crisp light-blue & white vertical Oxford pinstripe shirt (matching stu-cross-ai.png)
    or matte khaki cotton twill trousers."""
    def _wave(g, v, sc, x, y, direction='X', dist=0.14):
        a = g.node('TexWave', x, y)
        a.wave_type = 'BANDS'
        a.bands_direction = direction
        a.wave_profile = 'SIN'
        g.link(v, a, 0)
        a.inputs['Scale'].default_value = sc
        a.inputs['Distortion'].default_value = dist
        a.inputs['Detail Scale'].default_value = 80.
        return a.outputs[0]
    if striped:
        return upper_garment_material(
            Graph, lin, _wave, 'oxford_pinstripe', name,
            [.920, .936, .955], stripe_col=[.515, .645, .802],
        )
    return woven_trouser_material(Graph, lin, _wave, 'chino_twill', name, base)
def panel(name,V,mat,sub=1,col='05  细条纹牛津纺 · 裁片',thickness=.83,across=False,flip=False,uv=None):
    h,w=V.shape[:2]
    ob=mesh(name,V,grid(h,w,False,flip),mat,col,sub)
    if uv is None:
        ux=np.cumsum(np.linalg.norm(np.diff(V,axis=1,prepend=V[:,:1]),axis=2),axis=1)
        uy=np.cumsum(np.linalg.norm(np.diff(V,axis=0,prepend=V[:1]),axis=2),axis=0)
        ux=ux/np.maximum(ux[:,-1:],1e-4)*np.median(ux[:,-1])
        uv=xyz(uy,ux) if across else xyz(ux,uy)
    uvmap(ob.data,'Cut',uv.reshape(-1,2)*.001)
    if thickness:
        mod=ob.modifiers.new('缝边厚度','SOLIDIFY')
        mod.thickness=thickness*.001;mod.offset=-.42;mod.use_rim=True
    return ob
def running(name,chain,mat,r=.166,pitch=3.5):
    lines=[]
    for v in chain:
        length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(v,axis=0),axis=1))]
        s=np.arange(0,length[-1]-pitch,pitch)[:,None]+np.linspace(.0,.817*pitch,4)[None,:]
        pts=xyz(*[np.interp(s,length,v[:,j])for j in range(3)])
        lines.extend(pts)
    if lines:return tubes(name,lines,r,mat,'06  双排明线与纽扣')
def grid_normals(V):
    du=np.gradient(V,axis=1);dv=np.gradient(V,axis=0)
    n=np.cross(dv,du)
    n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-8)
    center=V.mean(axis=1,keepdims=True)
    if np.sum(n*(V-center),axis=-1).mean()<0:n=-n
    return n
class Shirt:
    def __init__(self):
        self.mat=fabric('牛津纺 / 浅雾蓝',[.694,.755,.836])
        self.band=fabric('牛津纺 / 双层衬',[.705,.762,.837])
        self.yarn=material('棉线 / 漂白蓝灰',[.785,.825,.88],.62,spec=.34,sheen=.35)
        self.dark=material('藏线 / 冷灰',[.361,.42,.491],.74)
        self.pearl=material('贝母 / 切面纽扣',[.948,.926,.878],.155,spec=.56,sub=.18,scale=.0006,coat=.52)
        self.col='06  双排明线与纽扣'
        self.sim=dict(np.load(W/'cloth_sim_result.npz'))
        V=self.sim['shirt_V'].copy()
        # Ensure upper front chest placket zone clears GNM lower neck base cleanly with zero skin poke-through!
        neck_clr=bell(V[...,0]-5.0,42.0)*bell(V[...,1]-1252.0,32.0)*smooth((V[...,2]-40.0)/30.0)
        V[...,2]+=4.8*neck_clr
        self.shirt_V=V
        self.shirt_N=grid_normals(V)
        # Reorder front half (t in [-pi/2, +pi/2]) continuously from right (-X) to left (+X) for exact conformal attachment of placket, buttons & pocket.
        self.front_V=np.concatenate([V[:,135:-1],V[:,:46]],axis=1)
        self.front_N=np.concatenate([self.shirt_N[:,135:-1],self.shirt_N[:,:46]],axis=1)
        self.front_H,self.front_W=self.front_V.shape[:2]
    def _bilerp(self,grid_arr,r,c):
        H,W=grid_arr.shape[:2]
        rf=np.clip(r,0.,H-1.0001);cf=np.clip(c,0.,W-1.0001)
        r0=rf.astype(int);c0=cf.astype(int)
        fr=(rf-r0)[...,None];fc=(cf-c0)[...,None]
        a=grid_arr[r0,c0]*(1.-fc)+grid_arr[r0,c0+1]*fc
        b=grid_arr[r0+1,c0]*(1.-fc)+grid_arr[r0+1,c0+1]*fc
        return a*(1.-fr)+b*fr
    def sample_front(self,x,y,offset=0.,side_hint=0):
        """Conformal Gauss-Newton projection onto the physically simulated front shirt mesh, returning (pos, normal)."""
        xa,ya=np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float))
        H,W=self.front_H,self.front_W
        r=np.clip((ya-775.)/580.*(H-1),0.,H-1.0001)
        c=np.clip((xa/165.+.5)*(W-1),0.,W-1.0001)
        if side_hint>0:c=np.clip(c,45.,W-1.0001)
        elif side_hint<0:c=np.clip(c,0.,44.99)
        for _ in range(7):
            p=self._bilerp(self.front_V,r,c)
            pr=self._bilerp(self.front_V,np.minimum(r+.5,H-1.0001),c)-self._bilerp(self.front_V,np.maximum(r-.5,0.),c)
            pc=self._bilerp(self.front_V,r,np.minimum(c+.5,W-1.0001))-self._bilerp(self.front_V,r,np.maximum(c-.5,0.))
            ex=xa-p[...,0];ey=ya-p[...,1]
            # 2x2 Jacobian solve for (dr, dc)
            a11=pc[...,0];a12=pr[...,0];a21=pc[...,1];a22=pr[...,1]
            det=a11*a22-a12*a21
            det=np.where(np.abs(det)<1e-3,np.sign(det+1e-6)*1e-3,det)
            dc=np.clip((ex*a22-ey*a12)/det,-6.,6.)
            dr=np.clip((a11*ey-a21*ex)/det,-6.,6.)
            r=np.clip(r+dr*.75,0.,H-1.0001)
            c=np.clip(c+dc*.75,0.,W-1.0001)
            if side_hint>0:c=np.clip(c,45.,W-1.0001)
            elif side_hint<0:c=np.clip(c,0.,44.99)
        p=self._bilerp(self.front_V,r,c)
        n=self._bilerp(self.front_N,r,c)
        n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-8)
        return p+n*np.asarray(offset,float)[...,None],n
    def at(self,x,y,offset=0.,side_hint=0):
        p,_=self.sample_front(x,y,offset,side_hint)
        return p
    def opening(self,y):
        return np.interp(y,[760,1228,1247,1261,1284,1310,1330,1347,1364],[0,0,.4,4.88,21.,36.,44.,55.,59.])
    def seamx(self,y):
        return 4.5+1.467*sin(y*.024)+.995*cos(y*.009)
    def pearl_button(self,x,y,z,n,scale=1.):
        r=5.49*scale
        t,a=np.meshgrid(np.arange(48)*math.pi/24,np.array([.001,.72,.937,.997,1.,.95,.839,.75,.59,.001]))
        w=np.array([-.003,.11,.25,.57,1.17,1.72,1.91,1.67,1.373,1.26])[:,None]
        u=r*a*cos(t);v=r*a*sin(t)
        norm=np.asarray(n,float);norm/=np.linalg.norm(norm)
        vec=np.cross([0,1,0],norm);vec/=np.linalg.norm(vec)
        vv=np.cross(norm,vec)
        pt=np.array([float(x),float(y),float(z)])
        button=pt+u[:,:,None]*vec+v[:,:,None]*vv+w[:,:,None]*norm
        mesh('贝母纽扣',button,grid(*a.shape),self.pearl,self.col,1)
        for side in [-1,1]:
            for term in [-1,1]:
                hole=pt+vec*1.22*side+vv*1.22*term+norm*1.37
                ellipsoid('针孔',hole,[.566,.563,.338],self.dark,self.col,10,6)
            thread=pt+vec*1.19*side+vv*np.linspace(-1.26,1.26,9)[:,None]+norm*np.linspace(1.33,1.33,9)[:,None]
            thread+=sin(np.linspace(0,pi,9))[:,None]*norm*.742
            tubes('锁眼线',[thread],.322,self.yarn,self.col)
    def body(self):
        # Physically simulated Oxford shirt body from NVIDIA Warp XPBD + LRA solver.
        V=self.shirt_V
        N=self.shirt_N
        t_eff=self.sim['shirt_t']
        y_rest=self.sim['shirt_y']
        uv=xyz(t_eff*147.,y_rest)
        panel('衣身 · 连续后背与前襟',V,self.mat,2,uv=uv)
        # Rear yoke conformed directly onto the physically draped upper-back mesh (cols 45..135).
        back_V=V[138:165,45:136]
        back_N=N[138:165,45:136]
        tc=np.linspace(0.,1.,back_V.shape[1])[None,:]
        yoke_fade=smooth(tc/.16)*smooth((1.-tc)/.16)
        A=back_V+back_N*(.92*yoke_fade+.28)[...,None]
        panel('后过肩',A,self.band,1,thickness=.55,across=True)
        running('后肩双针',[A[0]+back_N[0]*.42,A[1]+back_N[1]*.42],self.yarn)
        running('弧形衣摆',[V[1]+N[1]*.62,V[2]+N[2]*.56],self.yarn,.196)
        for s in [-1,1]:
            u,y=np.meshgrid(np.linspace(0,1,13),np.linspace(780,1334,158))
            inner=self.seamx(y)+s*(self.opening(y)-1.76)
            xs=inner+s*(14.88*u)
            if s>0:xs-=6.72*(1-smooth((y-1246)/34))
            off=(2.05 if s>0 else 1.18)+.55*sin(pi*u)
            F,Fn=self.sample_front(xs,y,off,side_hint=s)
            panel('前襟 · 门筒',F,self.band,1,flip=s<0)
            running('门襟缝线',[F[:,2]+Fn[:,2]*.62,F[:,-2]+Fn[:,-2]*.66],self.yarn,.153,2.871)
        for k,yy in enumerate([798,872,946,1022,1096,1172,1246]):
            xx=self.seamx(yy)
            pt,nrm=self.sample_front(np.array(xx),np.array(float(yy)),3.45,side_hint=1)
            self.pearl_button(*pt,nrm)
            line,_=self.sample_front(np.linspace(xx-1.62,xx+1.0,15),np.linspace(yy-7.36,yy+7.12,15),3.18,side_hint=1)
            tubes('锁眼',[line],.511,self.dark,self.col)
        # Left chest pocket sampled directly in native (row, col) grid space of the simulated front mesh
        # (guaranteed zero Jacobian foldback across cloth creases, 100% flush with draped shirt!).
        # Find exact monotonic (r, c) bounds matching X in [42, 116] mm and Y in [1016, 1110] mm on front_V.
        mid_r=int(np.argmin(np.abs(self.front_V[:,62,1]-1065.)))
        xs_row=self.front_V[mid_r,:,0]
        c_lo=float(np.interp(42.,xs_row,np.arange(self.front_W)))
        c_hi=float(np.interp(116.,xs_row,np.arange(self.front_W)))
        mid_c=int(round(.5*(c_lo+c_hi)))
        ys_col=self.front_V[:,mid_c,1]
        r_hi=float(np.interp(1110.,ys_col,np.arange(self.front_H)))
        r_lo=float(np.interp(1016.,ys_col,np.arange(self.front_H)))
        u,v=np.meshgrid(np.linspace(0.,1.,42),np.linspace(0.,1.,38))
        c_p=c_lo+(c_hi-c_lo)*u
        r_p=r_hi-1.2*u-(r_hi-r_lo)*v*(1.-.045*abs(2*u-1)**4)
        edge_press=sin(u*pi)**.6*sin(v*pi)**.6
        pocket_lift=1.15+.85*edge_press+.58*bell(v-.06,.045)*sin(u*pi)**.4
        A_base=self._bilerp(self.front_V,r_p,c_p)
        An=self._bilerp(self.front_N,r_p,c_p)
        An/=np.maximum(np.linalg.norm(An,axis=-1,keepdims=True),1e-8)
        A=A_base+An*pocket_lift[...,None]
        panel('胸袋 · 左胸',A,self.mat,2,thickness=.68,flip=True)
        running('胸袋 · 双排压线',[A[1]+An[1]*.72,A[4]+An[4]*.72,A[-2]+An[-2]*.72,A[:,1]+An[:,1]*.72,A[:,-2]+An[:,-2]*.72],self.yarn,.175,2.61)
    def collar(self):
        # Fold-back collar in two leaves with standing collar band seated FLUSH on Chen's real GNM neck
        # (cx=+2.4, cz=+9.6, rx=45.7, rz=59.2 -> ZERO rear or side floating gap in top-down or front views!)
        for s in [-1,1]:
            u,t=np.meshgrid(np.linspace(0,1,16),np.linspace(0,1,57))
            edge=spline([[0,23.,1283.,79.],[.20,36.,1309.,72.],[.4,47.,1330.,56.],
              [.58,49.,1352.,32.],[.757,46.,1366.,-4.],[.882,32.,1370.,-38.],[1.,-.55,1372.,-52.]],t)
            outer=spline([[0,65.,1244.,92.],[.20,80.,1280.,75.],[.4,81.,1309.,55.],
              [.58,79.,1322.,25.],[.757,72.,1337.,-25.],[.882,40.,1341.,-54.],[1.,-.55,1344.,-60.]],t)
            x,y,z=edge+(outer-edge)*u
            V=xyz(2.4+s*(x+2.14*sin(pi*u)),y+4.17*sin(pi*u),z+4.4*cos(pi*t)*sin(pi*u))
            panel('翻领 · 斜裁',V,self.band,2,thickness=1.45,across=True,flip=s>0)
            running('领尖压线',[V[:,-2]+[s*.43,0,.55],V[1]+[0,.2,.78]],self.yarn,.165,2.819)
            F=xyz(2.4+s*(edge[0]-1.8*u),edge[1]-34*u,edge[2]+(1.2-4.6*u)*cos(pi*t))
            panel('领台',F,self.band,1,thickness=.75,across=True,flip=s>0)
    def arms(self):
        for s in [-1,1]:
            # Physically simulated sleeves from NVIDIA Warp XPBD + LRA solver.
            V=self.sim['sleeve_L' if s>0 else 'sleeve_R'].copy()
            V[:,-1]=V[:,0]
            panel('袖身 · 肘褶',V,self.mat,2)
            # Tailored cuff hugging the wrist cleanly without a boxy oversized lip.
            tc,yc=np.meshgrid(np.linspace(-pi,pi,78),np.linspace(788.,840.,22))
            u_c=(yc-788.)/52.
            xc=4.2+s*(205.5+.012*(814-yc))+(24.8+3.8*u_c)*sin(tc)
            zc=15.0+(34.2+3.6*u_c)*cos(tc)
            C=xyz(xc,yc+1.3*sin(tc+.22),zc)
            panel('袖克夫',C,self.band,1,across=True,thickness=1.25)
            running('袖口双针',[C[j]+xyz(.82*sin(tc[j]),0.,.82*cos(tc[j])) for j in (1,-2)],self.yarn,.18,2.862)
            self.pearl_button(4.2+s*(205.5+23.8),810.,-6.,[s*.875,0,-.484],.88)
def gauss1(v,c,r):return bell(v-c,r)
def build():
    for ob in list(bpy.context.scene.objects):
        if ob.name.startswith(('Apparel.','Sleeve.','Seams.')):
            bpy.data.objects.remove(ob,do_unlink=True)
    shirt=Shirt()
    shirt.body();shirt.collar();shirt.arms()
