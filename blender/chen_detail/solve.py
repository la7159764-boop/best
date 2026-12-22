"""GNM v4 + GLR edge. Robust perspective fitting with an explicit expression prior."""
from pathlib import Path
import os,json,sys
os.environ['OPENBLAS_NUM_THREADS']='3'
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.linalg import solve
import numpy as np
HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]/'artifacts/chen-detail'
d=np.load(WORK/'gnm_head.npz')
l=np.load(WORK/'glr-pred.npz')
x0=d['template_vertex_positions'].astype(float)*1000
groups=dict(zip(d['vertex_group_names'].tolist(),d['vertex_groups']))
ids=l['ids']
obs=l['xy'].astype(float)
sigma=l['sigma'].reshape(-1)
mask=(groups['skin_exterior'][ids]>.5)|(groups['eyes'][ids]>.5)|(groups['teeth'][ids]>.5)
mask&=x0[ids,1]>176
idx=ids[mask]
expected=obs[mask]
w=np.clip(2/sigma[mask],.175,1.64)
is_eye=groups['eyes'][idx]>.5
w[is_eye]*=.14;w[groups['teeth'][idx]>.5]*=.76
w[groups['ears'][idx]>.5]*=.44
x=x0[idx]
B=np.concatenate([d['vertex_identity_basis'],d['expression_basis']]).astype(float)*1000
basis=B[:,idx].transpose(1,2,0)
def project(verts,pose,full=False):
    R=Rotation.from_rotvec(pose[:3]).as_matrix()
    xyz=(verts-[0,300,104])@R.T
    factor=pose[3]/(1-xyz[:,2:3]/pose[6])
    uv=xyz[:,:2]*[1,-1]*factor+pose[4:6]
    if full:return uv,xyz
    return uv
def refine():
    prior=np.r_[np.ones(253)*4.8,np.ones(383)*1.33]
    prior[-1]=1e4
    pose=np.array([0.,-.078,.01,2.25,505,355,1120.])
    coeffs=np.zeros(len(prior))
    for i in range(21):
        Y=x+basis@coeffs
        def loss(v):
            delta=(project(Y,v)-expected)*w[:,None]
            return np.r_[delta.ravel(),(v[6]-1000)*.029,(v[3]-2.194)*42,v[0]*41,v[2]*32]
        pose=least_squares(loss,pose,max_nfev=28,loss='soft_l1',f_scale=max(4,15-i*2),bounds=([-1,-1,-1,1,300,200,515],[1,1,1,4,730,700,2500])).x
        uv,coords=project(Y,pose,True)
        R=Rotation.from_rotvec(pose[:3]).as_matrix()
        J=R@basis
        scale=pose[3]/(1-coords[:,2:3]/pose[6])
        J=(J[:,:2]+J[:,2:3]*(coords[:,:2]/(pose[6]-coords[:,2:3]))[:,:,None])*(scale*[1,-1])[:,:,None]
        weights=w*np.maximum(1,np.linalg.norm(uv-expected,axis=1)/max(2.5,8-i))**(-.47)
        a=(J*weights[:,None,None]).reshape(-1,len(prior))
        b=(weights[:,None]*(expected-uv)).ravel()+a@coeffs
        lam=prior*max(.749,1.518-i*.204)
        coeffs=solve(a.T@a+np.diag(lam**2),a.T@b,assume_a='pos')
    error=np.linalg.norm(project(x+basis@coeffs,pose)-expected,axis=1)
    print('Camera',pose,'median residual',np.percentile(error,[25,50,80,95]),'N',len(idx))
    verts=x0+np.einsum('i,ijk->jk',coeffs,B)
    uv,world=project(verts,pose,True)
    print('identity norm',np.linalg.norm(coeffs[:253]),'expression norm',np.linalg.norm(coeffs[253:]))
    # Translate the reconstructed head to the measured interpupillary centre in the existing figure.
    pupils=np.array([verts[(groups[side]>.5)&(groups['pupils']>.5)].mean(0) for side in ['right_eye','left_eye']])
    target_scale=64.6/np.linalg.norm(pupils[1]-pupils[0])
    print('Scale',target_scale,'pupils',pupils)
    # Retain the slight head turn of the source portrait.
    unproject=Rotation.from_rotvec(pose[:3]*[.58,.62,.76]).as_matrix()
    world=(verts-pupils.mean(0))@unproject.T*target_scale+[6.,1486.,110.]
    print('bounds',world.min(0),world.max(0))
    for g in ['eyes','irises','pupils','scleras','ears','lower_lip','upper_lip','teeth','skin','chin_region']:
        sel=groups[g]>.5
        print(g,world[sel].min(0).round(1),world[sel].max(0).round(1),uv[sel].min(0).round(),uv[sel].max(0).round())
    np.savez_compressed(WORK/'solution.npz',world=world,uv=uv,verts=verts,coeffs=coeffs,pose=pose,observed=obs,ids=ids,sigma=sigma,error=error)
    np.savez_compressed(HERE/'chen_gnm_fit.npz',coeffs=coeffs,pose=pose)
    (WORK/'residual.json').write_text(json.dumps({'observations':len(obs),'fit_points':len(idx),'median_reprojection_error_px':float(np.median(error))},indent=2))
if __name__=='__main__':refine()
