"""Generate layered rooted guides on the fitted head. Lengths are millimetres."""
from pathlib import Path
import sys
import numpy as np
from numpy import pi,cos,sin
from scipy.spatial import cKDTree
from scipy.interpolate import CubicSpline
HERE=Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common_rig import resolve_hair_collisions_exact
W=HERE.parents[1]/'artifacts/chen-detail'
R=np.random.default_rng(6126335)
d=np.load(W/'model.npz')
SHIRT_V=np.load(W/'cloth_sim_result.npz')['shirt_V']
CHEN_GLASSES=dict(eye_y=1475.0, cx=5.8, z_lens=134.6, lens_rx=27.5, lens_ry=22.5, lens_dx=33.0, temple_x=74.5)
cloud=d['root']
C=np.array([13.,1490.,19.])
radii=np.array([81.,107.,94.])
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-8)
def smooth(x):
    t=np.clip(x,0,1)
    return t*t*(3-2*t)
def xyz(x,y,z):return np.stack(np.broadcast_arrays(x,y,z),-1)
def gauss(x,s):return np.exp(-(x/s)**2)
def random(n):return R.normal(0,1,(n,1))
def uniform(n,a,b):return R.uniform(a,b,(n,1))
# A polar support function over the actual fitted cranial skin.
directions=unit((cloud-C)/radii)
tree=cKDTree(directions)
length=np.linalg.norm((cloud-C)/radii,axis=1)
def attach(p):
    vec=unit((p-C)/radii)
    dist,ind=tree.query(vec,k=6)
    w=1./(.00006+dist**2)
    L=(w*length[ind]).sum(-1)/w.sum(-1)
    return C+vec*radii*L[...,None]-vec*.39
def spline(pts,m,knots=None):
    if knots is None:knots=np.linspace(0,1,pts.shape[1])
    # Use a cubic interpolation matrix so every follicle has independent control points.
    B=CubicSpline(knots,np.eye(len(knots)),axis=0,bc_type='natural')(np.linspace(0,1,m))
    return (B@pts).astype('f4')
def save(nm,P,radius,material):
    P=np.asarray(P,'f4')
    assert np.isfinite(P).all()
    radius=np.broadcast_to(radius,P.shape[:2]).astype('f4')
    np.savez(W/(nm+'.npz'),P=P,R=radius,mat=material)
    print(nm,P.shape,'tips',np.quantile(P[:,-1,1],[.01,.5,.99]).astype(int),'bounds',P.min((0,1)).round(2),P.max((0,1)).round(2))
def dress(label,guides,children,root_radius,clump,rough,mat,npoints=46,halo=0):
    P0=spline(guides,npoints)
    n=len(guides)*children
    t=np.linspace(0,1,npoints,dtype='f4')[None,:,None]
    # Disperse individual fibers smoothly away from shared parent locks.
    start=R.normal(size=(n,1,3)).astype('f4')
    end=R.normal(size=(n,1,3)).astype('f4')
    mid=R.normal(size=(n,1,3)).astype('f4')
    p=P0.repeat(children,axis=0)
    osc=R.uniform(0,pi*2,(n,1,3)).astype('f4')
    bend=np.maximum(0,sin(t*pi))
    p+=clump*(start*(1-t)+mid*bend*.494+end*t*.481)
    p+=rough*(sin(t*R.uniform(10,22,(n,1,1)).astype('f4')+osc)*.618+sin(t*41+osc)*.187)*smooth(t*11)
    p+=rough*end*t**5*.44
    p[:,:,1:2]+=R.normal(0,2.217 if label.find('fringe')<0 else 1.48,(n,1,1)).astype('f4')*t**4
    if halo:
        away=unit(p-C)
        p+=away*(halo*bend**1.5)*R.uniform(.12,1.31,(n,1,1)).astype('f4')
    roots=attach(p[:,0])
    p+=(roots-p[:,0])[:,None,:]*(1-smooth(t*7))
    # Enforce a gentle oval dome envelope + strict cranial collision clearance so hair NEVER clips under the scalp mesh.
    x,y,z=p.transpose(2,0,1)
    if 'fringe' not in label:
        y_dome=1610.0-.0046*(x-8.0)**2-.0024*(z-4.0)**2
        crown_zone=smooth((y-1554.)/36.)*smooth(t[:,:,0]*8.)
        center_lift=6.5*gauss(x-8.0,26.)*gauss(z-4.,72.)*smooth((y-1550.)/38.)*smooth(t[:,:,0]*6.)
        y+=center_lift
        excess=np.maximum(0.,y-y_dome)
        y-=excess*.82*crown_zone
        # Physical layers bend as groups. Apply coherent differences to neighbouring
        # guides and reduce flying ends. This also keeps the back part from splitting.
        ang=np.arctan2(x-10,z-15)
        loose=gauss(x-14,48.)*smooth((-z-15)/65.)
        leave=smooth((1492.-y)/191.)
        curlZ=smooth((-z-35)/54.)*smooth((1558-y)/132)
        x+=curlZ*(4.2+4.8*sin(y*.031+2*ang))*gauss(x-14,50.)
        x+=leave*(3.4*sin(13*ang+y*.042)+3.2*cos(6.*ang+y*.036))*(1-.88*loose)
        z+=(2.1*sin(17.*ang+y*.041)+3.8*cos(6.*ang-y*.032))*leave*(1-.68*loose)
        y+=smooth((1351.-y)/119.)*(8.2*sin(17.*ang)+7.6*cos(10.*ang))
        if label in ("whorl","veil"):
            x+=smooth((1540.-y)/175.)*(5.8*np.sin(y*.028+x*.012)+random(n)*3.2)
            z-=smooth((1460.-y)/150.)*4.8
            y-=smooth((1358.-y)/160.)*random(n)*3.0
        # Strict scalp-surface collision pushout: keep every point above the ear line safely outside the cranial skin.
        upper_mask=(y>1460.)&(t[:,:,0]>.03)
        if np.any(upper_mask):
            pts_u=p[upper_mask]
            vec_u=unit((pts_u-C)/radii)
            r_cur=np.linalg.norm((pts_u-C)/radii,axis=-1)
            dist_u,ind_u=tree.query(vec_u,k=4)
            w_u=1./(.0001+dist_u**2)
            r_surf=(w_u*length[ind_u]).sum(-1)/w_u.sum(-1)
            t_u=np.broadcast_to(t[:,:,0],y.shape)[upper_mask]
            min_clear=(.042 if label!='under' else .024)*smooth((t_u-.03)/.12)
            r_min=r_surf+min_clear
            push=np.maximum(0.,r_min-r_cur)
            if np.any(push>0):
                p[upper_mask]=pts_u+vec_u*radii*push[:,None]
    # Exact 3D mesh-based hair vs face/cheek/jaw/ear/eyewear/shirt-collar collision resolution (ZERO penetration!)
    p = resolve_hair_collisions_exact(
        p, d['v'], d['q'], d['skin'],
        glasses_cfg=CHEN_GLASSES,
        garment_V=SHIRT_V,
        collar_clearance_mm=19.0,
        is_fringe=('fringe' in label),
        eye_y=1475.0, head_cx=6.0,
    )
    density=R.uniform(.713,1.123,(n,1)).astype('f4')
    radius=root_radius*density*( .72+.28*smooth(t[:,:,0]/.046))*(1-.95*smooth((t[:,:,0]-.826)/.174))
    save(label,p,radius,mat)

def main_guides(side,n,inner=False,halo=False):
    # Soft off-center natural part flowing smoothly around a rounded oval crown with feathered clavicle tips.
    alpha=(np.arange(n)[:,None]+uniform(n,.02,.98))/n
    phi=.66+alpha*(pi-.61)
    if halo:phi+=random(n)*.028
    theta=np.interp(phi,[.58,1.04,1.62,2.175,2.814,3.204],[.84,.54,.10,-.32,-.76,-1.05])
    theta+=random(n)*.041
    off=uniform(n,.0,.105)
    if inner:off+=uniform(n,.12,.82)
    f=R.uniform(0,2*pi,(n,1))
    # Curve smoothly around the skull; keep a gentle natural rounded crown silhouette without side-horn bulges.
    part_shift=-.028+.022*sin(alpha*pi*1.3)
    unitroot=unit(xyz(part_shift+side*off*.84-.030*cos(theta*4.7),cos(theta),sin(theta)))
    start=attach(C+radii*unitroot)
    thickness=uniform(n,4.2,11.6) if not inner else uniform(n,-1.0,6.8)
    if halo:thickness+=1.8
    movement=random(n)*.048
    path=[start]
    for t in [.125,.273,.457,.638,.823,1.]:
        a=phi+movement*sin(pi*t)+.028*sin(f+t*4.)*sin(pi*t)
        direction=xyz(side*sin(a),-.052+0*a,cos(a))
        angle=np.arccos(np.clip(np.sum(direction*unitroot,axis=2),-.999,.999))[:,:,None]
        di=unit((sin((1-t)*angle)*unitroot+sin(t*angle)*direction)/sin(angle))
        # Subtle lift right near the central part (t~0.14) tapering smoothly down along the sides (no twin top humps).
        crown_round=2.6*gauss(t-.16,.18)*(1.-.32*alpha)
        p=C+di*(radii+(thickness*.88+crown_round)[:,:,None]*smooth(t*3.8))
        p[:,0,1]+=((3.6 if not inner else 1.4)*gauss(t-.14,.16)*(1-.36*alpha)).ravel()
        p[:,0,2]-=smooth((alpha[:,0]-.54)*2.3)*4.8*t
        # Gently clear the outer eyewear lens edges so side-framing locks frame the glasses cleanly without poking across the lens.
        lens_clear=gauss(p[:,0,1]-1478.,34.)*smooth((.90-phi[:,0])/.22)*smooth(t*2.5)
        p[:,0,0]+=side*5.5*lens_clear
        path.append(p)
    jaw=path[-1][:,0,:].copy()
    # Natural feathered layering: varied lengths so front/side ends taper organically instead of a blunt horizontal chop.
    length=R.normal(0,13.5,(n,1))+R.uniform(-16.0,16.0,(n,1))
    front=1.-smooth((phi-.96)/.65)
    back=smooth((phi-1.36)/.68)
    layer_step=18.*front*smooth((1.05-phi)/.35)+14.*sin(phi*9.+side*.8)
    end_y=1244.+length+layer_step-8*back+12*sin(7*phi+side*.64)+6*sin(phi*21)
    if inner:end_y+=15.0
    gather=R.uniform(-1,1,(n,1))
    wave=R.uniform(.64,1.34,(n,1))
    if halo:wave*=1.12
    for u in [.156,.338,.507,.656,.777,.894,1.]:
        y=jaw[:,1:2]*(1-u)+end_y*u
        t=smooth((u-.106)/.837)
        s=sin(phi)
        drape=4.2+5.2*wave*sin(6.4*u+1.65*phi+.38*side+gather*.38)
        x=(93.+3.8*t+drape+(thickness-10.0)*.48)*s
        x+=front*(3.5+1.8*side)+4.8*t*wave*sin(10.0*u+phi*5+f*.043)
        # Gently feather face-framing ends with subtle natural collarbone outward flip (matching stu-cross-ai.png!)
        inward_tip=front*(12.*t-4.5*smooth((u-.78)/.22))
        x-=inward_tip
        x-=smooth((phi-2.43)/.67)*4.5
        x+=gather*(5.2*t+2.1)
        x+=t**4*(6.2*sin(phi*6.+side*.6)+2.6*gather)*(1.-.55*front)
        x=10+side*x
        # Keep frontal locks draped softly along cheek/clavicle with slight natural inward turn at the tips.
        tofront=1-smooth((phi-1.26)/.32)
        z0=19+(93+thickness+8.2*wave*sin(7.0*u+phi*.63))*cos(phi)
        zfront=88.+5.2*sin(6.5*u+f*.064)+.38*thickness-16*smooth((phi-.80)/.55)-11.5*smooth((u-.66)/.34)
        zback=-108.-6.5*cos(phi*2.11)-thickness-5.8*wave*sin(6.2*u+phi*2.15)
        zfinal=tofront*zfront+(1-tofront)*zback
        z=z0+(zfinal-z0)*smooth((u-.32)/.62)+gather*(3.2*t+1.1)
        z+=t**5*(8.5*sin(phi*6.5+side*2.2)+4.5*gather)*(1.-.65*front)
        # Very gentle feathering over the shoulder ridge (eliminates blunt side shelf).
        y+=gauss(phi-1.42,.26)*14.*smooth((u-.12)/1.0)
        x=jaw[:,0:1]+(x-jaw[:,0:1])*smooth(u/.34)
        z=jaw[:,2:3]+(z-jaw[:,2:3])*smooth(u/.24)
        x+=side*gauss(phi-1.44,.29)*4.0*smooth(u/.38)
        path.append(xyz(x,y,z))
    return np.concatenate(path,axis=1)
def fringe(side,n,thin=False):
    # Natural wispy Korean-style airy bangs sweeping smoothly from the crown/forehead with gentle inward curve.
    d=uniform(n,.005,1.)
    t=uniform(n,.44,.86)
    p0=attach(C+xyz(-2+side*uniform(n,.5,26.),106*cos(t),94*sin(t)))
    end=side*(2.+56.*d)+7.5+random(n)*5.8
    y=1498.-12.*(d**1.7)+random(n)*5.8+8.5*sin(d*4.1+.15)
    if thin:y-=8.5
    alpha=uniform(n,.0,1.)
    c1=xyz(5.5+side*(4.+18*d),1586.-10*d+7*alpha,84.+7.*alpha)
    c2=xyz(5.5+side*(4.+26.*d),1570.+5*alpha,109.+7*alpha-8*d)
    c3=xyz(6.+side*(2.5+35*d),1547.+3.5*alpha,124.+4.5*alpha-12*d**2)
    c4=xyz(6.5+side*(1.5+43*d),1524.+4.5*sin(4.6*d),127.+5.5*alpha-17*d**2)
    c5=xyz(end,y,122.+8*alpha-16*d**2)
    return np.concatenate([p0,c1,c2,c3,c4,c5],axis=1)
def crossover(n):
    # Smooth spherical-geodesic occipital strands filling the central crown peak and gliding seamlessly down the back with staggered transition heights (zero horizontal shading band, zero top dip).
    q=np.clip(R.normal(0.,.54,(n,1)),-1.12,1.12)
    lat=uniform(n,.02,.96)
    grp=R.integers(0,24,(n,1))
    phase=grp*.74
    dist=R.normal(0,1.6,(n,1))
    j=uniform(n,-1.,1.)
    # Start across the top crown apex (theta_r spanning +0.18 to -0.78) so the central crown silhouette is smoothly domed with zero center dip.
    theta_r=.18-.96*lat
    phi_r=q*.52+.06*sin(lat*pi)
    u_root=unit(xyz(sin(phi_r)*cos(theta_r),cos(theta_r)*cos(phi_r*.55),sin(theta_r)*cos(phi_r*.5)))
    start=attach(C+radii*u_root)
    thick=uniform(n,6.2,13.4)
    # Broadly stagger the occipital transition latitude per strand so posterior shading is 100% seamless from crown to tips.
    occ_y_var=-.06-.38*uniform(n,0.,1.)
    target_dir=unit(xyz(sin(q*1.06)*.82,occ_y_var,-cos(q*1.06)*.95))
    upper=[]
    for ts in [.18,.38,.58,.78,1.0]:
        ang_s=np.arccos(np.clip(np.sum(u_root*target_dir,axis=2),-.999,.999))[:,:,None]
        di=unit((sin((1-ts)*ang_s)*u_root+sin(ts*ang_s)*target_dir)/np.maximum(sin(ang_s),1e-5))
        rad_off=(thick*(.86+.18*sin(ts*pi))+3.6*sin(ts*pi))[:,:,None]*smooth(ts*2.6)
        pt=C+di*(radii+rad_off)
        pt[:,0,0]+=((4.0*sin(phase*.25+ts*3.2)+2.4*j)*sin(ts*pi)).ravel()
        upper.append(pt)
    occ=upper[-1][:,0,:].copy()
    offset=3.4*sin(8.*q+phase*.08)+dist
    def guide(x,y,z):
        return xyz(x+offset,y,z+3.6*j+dist)
    end_x=9.+q*66.+5.8*sin(q*6.2+phase*.8)
    end_y=1240.+16.*sin(q*6.1+.85)+10.*cos(11*q)+R.normal(0,10.5,(n,1))
    # Continuous tangent-matched lower drape interpolated smoothly from each strand's own occ height (no fixed horizontal kink).
    y_span=occ[:,1:2]-end_y
    z_occ=occ[:,2:3]
    p6=guide(occ[:,0:1]*.72+(8.+q*55.)*.28,occ[:,1:2]-.18*y_span,z_occ*.68+(-102.+13.*q*q)*.32)
    p7=guide(occ[:,0:1]*.35+(7.5+q*57.+5.5*cos(q*5.2))*.65,occ[:,1:2]-.36*y_span,z_occ*.35+(-109.+11.*q*q+5.*cos(q*5.8+.7))*.65)
    p8=guide(8.+q*60.+5.8*cos(q*6.2+.2),occ[:,1:2]-.54*y_span,-118.+6.*q*q+4.0*cos(q*6.0+.9))
    p9=guide(6.+q*65.+7.5*sin(q*4.8)+2.*gauss(j,.6),occ[:,1:2]-.72*y_span,-130.+3.*q*q+3.8*sin(q*4.4+1.2))
    p10=guide(end_x,end_y+18.,-129.+3.*q*q+5.8*sin(q*4.4+j))
    p11=guide(end_x+6.5*j+3.2*sin(q*6.1),end_y,-123.+9.*gauss(q,.62)+4.2*sin(q*4.1))
    return np.concatenate([start]+upper+[p6,p7,p8,p9,p10,p11],axis=1)
def wisps(n):
    s=R.choice([-1.,1.],size=(n,1))
    a=uniform(n,.12,1.)
    u=s*a
    z=R.uniform(-1,1,(n,1))
    m=R.uniform(-1,1,(n,1))
    start=attach(xyz(10+u*42.,1558+12*a,82+z*12))
    return np.concatenate([start,xyz(6+u*56.,1566+5*z,118-15*a+6*m),
            xyz(6+u*74,1534+z*3,130-15*a+4*m),xyz(6+u*77,1498+10*m,125-11*a+5*z),
            xyz(6+u*66,1484.+22*m+16*abs(u),118-10*a+6*z)],axis=1)
def build():
    # Exactly 100,000 independent hair strands across 10 anatomical layers (~4.01M control points).
    both=lambda n,inner=False,halo=False:np.concatenate([main_guides(s,n,inner,halo) for s in [-1,1]])
    dress('under',both(550,True),20,.055,4.1,.92,0,40)                  # 22,000
    dress('main',both(1000),21,.048,2.45,.84,1,40)                      # 42,000
    dress('silk',both(500),14,.043,2.38,.92,2,40)                       # 14,000
    dress('edge',both(375,False,True),6,.040,2.95,1.24,1,40,halo=4.4)   #  4,500
    dress('fly',both(300,False,True),3,.029,1.95,1.88,2,40,halo=9.2)    #  1,800
    dress('fringe',np.concatenate([fringe(s,40) for s in [-1,1]]),9,.032,.68,.56,1,28)          # 720
    dress('fringe_light',np.concatenate([fringe(s,40,True) for s in [-1,1]]),4,.028,.64,.74,2,28) # 320
    dress('whorl',crossover(620),19,.044,1.94,.62,1,42)                 # 11,780
    dress('veil',crossover(320),8,.038,1.76,.52,2,42,halo=4.6)          #  2,560
    dress('fringe_wisp',wisps(160),2,.028,.62,.42,1,28)                 #    320
    # Sum = 22000+42000+14000+4500+1800+720+320+11780+2560+320 = 100,000 EXACT!
if __name__=='__main__':build()
