"""Build editable GNM quad data and source-aligned UVs in the model's metric space."""
from pathlib import Path
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from PIL import Image
import json
HERE=Path(__file__).resolve().parent
W=HERE.parents[1]/'artifacts/chen-detail'
def smooth(x):
    a=np.clip(x,0,1)
    return a*a*(3.-2*a)
def bell(x,s):return np.exp(-(x/s)**2)
d=np.load(W/'gnm_head.npz');q=d['quads'];solution=np.load(W/'solution.npz')
pts=solution['world'].copy();original=solution['verts']
ids=solution['ids'];src=solution['uv']
nms=d['vertex_group_names']
groups=dict(zip(nms,d['vertex_groups']>.5))
clear=np.load(W/'glr-clear.npz')
mask=groups['skin_exterior'][ids] & (original[ids,1]>180)& (solution['sigma'].ravel()<8)
mask &= ~groups['ears'][ids]
a=src[ids[mask]]
b=clear['xy'][mask]
# Map topology to the relit skin reference through homologous landmarks.
model=RBFInterpolator(a,b,smoothing=508,kernel='thin_plate_spline')
uv=model(src)
sx,sy=Image.open(HERE/'diffuse_reference.png').size
# Geometry at the neckline must meet the existing shirt collar, without a second neck or dark cavity.
X,Y,Z=pts.T
blend=smooth((1433-Y)/98)*smooth((90-Z)/20)
X-=(11+(.18*(1380-Y)))*(blend)
Z-=blend*5
neck=smooth((1411-Y)/61.)*smooth((100-Z)/37.)
X[:]=6+(X-6)*(1-neck*.14)
Z[:]=Z+6*neck
# Keep outer GNM shoulders tucked inside the shirt while seating the anterior collarbone/sternum cleanly 4.5mm BEHIND the shirt placket (never clipping through the front fabric, never leaving a dark cavity).
fade=smooth((1359-Y)/52.)
outer_sh=smooth((np.abs(X-6)-52.)/26.)
X[:]=6+(X-6)*(1-fade*(.20+.24*outer_sh))
front_chest=smooth((1358-Y)/55.)*smooth((Z+8.)/32.)*smooth((76.-np.abs(X-6))/24.)
shirt_front_z=np.interp(Y,[1225.,1248.,1272.,1296.,1318.,1332.,1346.,1367.],[104.,97.,90.,82.,72.,64.,57.,52.])
target_z=np.minimum(Z+front_chest*34.,shirt_front_z-4.5)
Z[:]=np.where(front_chest>.01,Z*(1-front_chest)+target_z*front_chest,Z*(1-.14*fade))
# Select longitudinal skin swatches with a soft blend to hide ear/neck projection boundaries.
ax=abs(original[:,0]);cy=original[:,1];depth=original[:,2]
skin_mask=smooth((depth-47)/47)*smooth((165-np.abs(cy-279))/32)
skin_mask*=smooth((359-cy)/20)*smooth((Y-1356)/24)
skin_mask*=smooth((ax*-1+73)/17)
skin_mask*=smooth((uv[:,0]-335)/60)*smooth((920-uv[:,0])/55)
skin_mask*=smooth((uv[:,1]-205)/62)*smooth((1000-uv[:,1])/98)
skin_mask*=1-.49*bell(uv[:,1]-799,24)*bell(np.abs(uv[:,0]-628)-131,21)
skin_mask[groups['ears']]=0
skin_mask[groups['mouth_sock']]=0
# Automatically suppress hair/shadow pixel bleed from diffuse_reference along the jaw, temples, and lower cheeks.
ref_im=np.array(Image.open(HERE/'diffuse_reference.png').convert('RGB'),dtype=float)/255.
px=np.clip(np.round(uv[:,0]).astype(int),0,sx-1)
py=np.clip(np.round(uv[:,1]).astype(int),0,sy-1)
sampled=ref_im[py,px]
lum=sampled[:,0]*.299+sampled[:,1]*.587+sampled[:,2]*.114
lip=groups['upper_lip']|groups['lower_lip']
socket=groups['eye_sockets']
inner=groups['mouth_sock']
perimeter=(~lip)&(~socket)&(~inner)&((Y<1442)|(ax>44.)|(Y>1528))
hair_guard=smooth((lum-.36)/.18)
skin_mask=np.where(perimeter,skin_mask*hair_guard,skin_mask)
# Extra clean fade on the lower jaw edge where reference hair meets skin.
jaw_edge=smooth((1446-Y)/32.)*smooth((ax-36.)/24.)
skin_mask*=1.-.85*jaw_edge*smooth((.56-lum)/.16)
uv=np.clip(uv/[sx,sy],.0001,.9999)
uv[:,1]=1-uv[:,1]
# Per-vertex cosmetic masks calibrated to the linear diffuse_reference cheek/neck tone for seamless transitions.
t=np.clip((Y-1310)/175,0,1)
pigment=np.tile([.512,.254,.178],(len(pts),1))*(.935+.065*t[:,None])
pigment[groups['ears']]*=[1.01,.86,.83]
pigment[inner]=[.105,.018,.020]
pigment[socket]=[.31,.088,.076]
pigment[lip]=[.46,.106,.092]
# Remove stray forehead/temple projection at grazing angles.
groups['scalp']=groups['skin_exterior']&(Y>1434)&((original[:,2]<49)|(Y>1576))
pigment[groups['scalp']]*=[.82,.78,.75]
# Iris and pupil shading in eye-specific local polar coordinates.
eyeuv=np.zeros_like(uv)
for side in ['left_eye','right_eye']:
    sel=groups[side];pup=sel&groups['pupils']
    center=original[pup].mean(0)
    loc=(original[sel]-center)/12.19+.5
    eyeuv[sel]=loc[:,:2]
    # Aim the gaze at the viewer, compensating the estimated head turn.
    c=pts[sel].mean(0)
    from scipy.spatial.transform import Rotation
    pts[sel]=(pts[sel]-c)@Rotation.from_rotvec([.024,.063,0.]).as_matrix().T+c
    pts[sel,1]-=2.07
    # Move the pupils towards a shared, relaxed focal point.
    pts[sel,0]-=.07*np.sign(c[0]-6.)
tags=np.zeros(len(q),int)
def tag(name,n):
    tags[groups[name][q].mean(1)>.5]=n
tag('mouth_sock',2);tag('gums',3);tag('tongue',3);tag('teeth',4)
tags[lip[q].mean(1)>.46]=1
tag('eye_interiors',5);tag('eye_exteriors',6)
tags[groups['eye_sockets'][q].mean(1)>.7]=7
skin=groups['skin'][q].all(1)
tags[~skin & groups['eyes'][q].all(1)&(tags==0)]=5
# Match the photographed smile with upper incisors in front of the lower row.
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
pts[groups['lower_teeth_and_gums'],1]-=6.0
pts[groups['lower_teeth_and_gums'],2]-=2.3
pts[groups['upper_teeth_and_gums'],1]-=.84
teeth=q[tags==4]
graph=coo_matrix((np.ones(teeth.size),(teeth.ravel(),np.roll(teeth,1,axis=1).ravel())),shape=(len(pts),len(pts)))
_,labels=connected_components(graph,directed=False)
for k in set(labels[teeth.ravel()]):
    m=labels==k;center=pts[m].mean(0)
    pts[m]=(pts[m]-center)*[1.084,1.038,1.013]+center
    if center[1]>1412 and center[2]>101:
        pts[m,1]+=.257*np.sin(k*2.227)
        pts[m,2]-=.222*np.cos(k*2.227)
# Hair root targets measured directly on the deformed cranial surface.
root=pts[(Y>1440)&groups['skin_exterior']&~groups['ears']]
print('mesh sections',np.bincount(tags),'depth fit',np.median(solution['error']))
print('neck spans',[(y,pts[abs(Y-y)<5].min(0).round(1).tolist(),pts[abs(Y-y)<5].max(0).round(1).tolist()) for y in [1300,1320,1340,1360]])
# Inspect open mesh boundaries when rebuilding the solve.
eye_edge=[]
tri=q[skin]
edge=np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,3]],tri[:,[3,0]]]),axis=1)
ed,cnt=np.unique(edge,axis=0,return_counts=True)
idx=np.unique(ed[cnt==1])
print('boundaries',len(idx),pts[idx].min(0),pts[idx].max(0))
print('eye apertures',len(idx[pts[idx,1]>1460]))
# Sample the periorbital curves on the fitted facial mesh, without stamping dark lashes into the diffuse layer.
for side in [-1,1]:
    ind=idx[(pts[idx,1]>1470)&(pts[idx,2]>75)&((pts[idx,0]-6)*side>0)]
    print('rim',len(ind),pts[ind][:4])
np.savez_compressed(W/'model.npz',v=pts,q=q,uv=uv,eyeuv=eyeuv,tags=tags,mask=skin_mask,pigment=pigment,root=root,idx=idx,orig=original,skin=skin)
