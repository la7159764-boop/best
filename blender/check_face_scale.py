"""Measure the exported neutral face against PR #5, allowing translation only."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from check_transplant import Actor

# Source eye centre x/y, centre of the closed mouth, depth of the lips,
# target lip depth and translation below the original armature's eye line (mm).
markers={
    'student-f':(4,1140,1080.5,101,144,6),
    'student-m':(4.3,1137.8,1079.5,53,156,14),
    'teacher-f':(2.7,1134,1078,48,154,10),
    'teacher-m':(-3.5,1151.4,1091,41,158,12),
}


def measure(role,tier):
    src=Actor(Path('public/models',role+'.glb').read_bytes())
    base=src.doc['meshes'][0]['primitives'][0]
    p=src.read(base['attributes']['POSITION']).astype(float)*1000
    cx,eye,lip,depth,forward,sink=markers[role]
    x,y,z=p.T
    # Restrict the comparison to the original front surface from the chin
    # through the brows. Exclude clothing, nape, and hair over the shoulders.
    probe=np.unique(p[(abs(x-cx)<60)&(y>lip-26)&(y<eye+40)&(z>depth-36)],axis=0)
    obj=Actor((Path('public/anatomy')/tier/(role+'.glb')).read_bytes())
    rest=obj.read(obj.skin['inverseBindMatrices']).astype(float).reshape(-1,4,4).transpose(0,2,1)
    anchors=[np.linalg.inv(rest[i])[1,3] for i,b in enumerate(obj.bones) if b['name'] in ('eye.L','eye.R')]
    assert len(anchors)==2
    height=np.mean(anchors)*1000-sink
    q=obj.attr('HeadPR5').astype(float)*1000+[cx,eye-height,depth-forward]
    distance,idx=cKDTree(q).query(probe)
    assert len(probe)>1400 and distance.max()<.001,(role,tier,distance.max())
    scale=np.ptp(q[idx],axis=0)/np.ptp(probe,axis=0)
    assert np.max(np.abs(scale-1))<.00001
    def relief(v):
        x,y,z=v.T
        nose=z[(abs(x-cx)<9)&(y>lip+12)&(y<eye-5)].max()
        cheeks=z[(abs(x-cx)>27)&(abs(x-cx)<44)&(y>lip+14)&(y<eye-8)]
        return round(float(nose-np.median(cheeks)),3)
    return dict(role=role,tier=tier or 'desktop',source_points=len(probe),
                maximum_error_mm=round(float(distance.max()),6),
                span_ratio_xyz=scale.round(6).tolist(),
                nose_to_cheek_mm=[relief(probe),relief(q[idx])])


if __name__=='__main__':
    checks=[measure(name,tier) for name in markers for tier in ('','mobile')]
    print(json.dumps(checks,indent=2))
    Path('deliverables/skin/scale.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf8')
