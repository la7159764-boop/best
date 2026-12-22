from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
base=Path(__file__).resolve().parents[2]/'third_party/open_anatomy/mpfb2/src/mpfb/data/3dobjs/base.obj'
v=[];groups={}
for line in base.read_text().splitlines():
    if line.startswith('v '):v.append([float(t) for t in line.split()[1:]])
    if line.startswith('g '):key=line[2:].strip()
    if line.startswith('f '):groups.setdefault(key,[]).append([int(t.split('/')[0])-1 for t in line.split()[1:]])
v=np.array(v)
def landmark(s):
    return v[np.unique(np.hstack(groups['joint-l-'+s]))].mean(0)
def unit(a):return a/np.linalg.norm(a)
center=landmark('hand')
joints=np.array([[landmark('finger-%d-%d'%(f,t)) for t in range(1,5)] for f in range(1,6)])
end=joints[2:4,0].mean(0)
up=unit(center-end)
side=unit(np.cross(up,joints[1,0]-joints[4,0]))
rot=np.array([side,up,np.cross(side,up)])
def local(p):
    return (p-center)@rot.T*98.
f=np.array(groups['body'])
pts=local(v)
mask=(pts[:,1]<38)&(pts[:,1]>-215)&(abs(pts[:,0])<99)&(abs(pts[:,2])<119)&(v[:,0]>3.164)
q=f[mask[f].all(1)]
ids,idx=np.unique(q,return_inverse=True);q=idx.reshape(-1,4)
vertices=pts[ids]
print('landmarks',local(joints).round(),vertices.min(0),vertices.max(0),len(q),len(ids))
g=coo_matrix((np.ones(q.size),(q.ravel(),np.roll(q,1,axis=1).ravel())),shape=(len(ids),len(ids)))
n,l=connected_components(g,directed=False)
print(n,np.bincount(l),np.linalg.det(rot))
# Remap the relaxed A-pose hand to the slightly turned palm of the standing reference.
direction=local(joints)
def pose(a):
    x,y,z=a.T.copy()
    t=np.clip(-y/158.,0,1)
    palm=.897
    x=x*.85-26.*t**3+9.*t
    z*=.883
    ax=.137
    x,z=x*np.cos(ax)+z*np.sin(ax),z*np.cos(ax)-x*np.sin(ax)
    return np.stack([x,y*.915,z],-1)
P=pose(vertices)
print('pose bounds',P.min(0),P.max(0))
print('finger position',pose(direction.reshape(-1,3)).round())
np.savez_compressed(Path(__file__).with_name('palms.npz'),P=P,Q=q,center=joints,j=pose(direction.reshape(-1,3)).reshape(5,4,3))
