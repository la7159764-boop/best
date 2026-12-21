"""Compare the rebuilt bodies and authored actions against 6dfac1c."""
from pathlib import Path
import numpy as np
import hashlib,json,subprocess

revision='6dfac1c5d604735d8cb22fb17a129b288f24a6e4'
roles=['student-f','student-m','teacher-f','teacher-m']
def old(path):
    return subprocess.check_output(['git','show',revision+':'+path.as_posix()])

class Actor:
    def __init__(self,data):
        end=20+int.from_bytes(data[12:16],'little')
        self.doc=json.loads(data[20:end])
        self.binary=memoryview(data)[end+8:]
        self.meshes={m['name']:m['primitives'][0] for m in self.doc['meshes']}
        self.nodes=[dict(n) for n in self.doc['nodes']]
        self.skin=self.doc['skins'][0]
        self.bones=[self.nodes[k] for k in self.skin['joints']]

    def buffer(self,i):
        v=self.doc['bufferViews'][i]
        offset=v.get('byteOffset',0)
        return self.binary[offset:offset+v['byteLength']]

    def read(self,i):
        a=self.doc['accessors'][i]
        dtype={5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]
        size=dict(VEC2=2,VEC3=3,VEC4=4,MAT4=16,SCALAR=1)[a['type']]
        v=np.zeros((a['count'],size),dtype=dtype)
        if 'bufferView' in a:
            v[:]=np.frombuffer(self.buffer(a['bufferView']),dtype).reshape(v.shape)
        if 'sparse' in a:
            s=a['sparse']
            k=np.frombuffer(self.buffer(s['indices']['bufferView']),{5121:'u1',5123:'<u2',5125:'<u4'}[s['indices']['componentType']])
            v[k]=np.frombuffer(self.buffer(s['values']['bufferView']),dtype).reshape(-1,size)
        return v

    def attr(self,name,field='POSITION'):
        return self.read(self.meshes[name]['attributes'][field])

    def faces(self,name):
        return self.read(self.meshes[name]['indices']).reshape(-1,3)

    def identity(self,name):
        m=self.meshes[name]
        h=hashlib.sha256()
        h.update(self.faces(name).tobytes())
        for key in sorted(m['attributes']):
            h.update(self.attr(name,key).tobytes())
        for target in m.get('targets',[]):
            for key in sorted(target): h.update(self.read(target[key]).tobytes())
        mat=self.doc['materials'][m['material']]
        info=mat['pbrMetallicRoughness']['baseColorTexture']
        tex=self.doc['textures'][info['index']]['extensions']['EXT_texture_webp']['source']
        h.update(self.buffer(self.doc['images'][tex]['bufferView']))
        return h.hexdigest()


def compare(path):
    a,b=Actor(old(path)),Actor(path.read_bytes())
    common=['Shoes','Garment','Teeth','Tongue']
    for name in common:
        assert a.identity(name)==b.identity(name), (path,name,'changed mesh, morph, UV or texture')
    assert a.bones==b.bones and len(b.bones)==243
    assert np.array_equal(a.read(a.skin['inverseBindMatrices']),b.read(b.skin['inverseBindMatrices']))
    # Compare sorted vertex records on both sides of the export. Duplicate
    # vertices at UV seams must not change skinning or muscle actuation.
    ceiling=b.attr('Dermis')[:,1].max()-.065
    def body(obj):
        p=obj.attr('Dermis')
        fields=[obj.attr('Dermis',key) for key in ['POSITION','JOINTS_0','WEIGHTS_0']]
        fields.extend(obj.read(t['POSITION']) for t in obj.meshes['Dermis'].get('targets',[]))
        return sorted(np.column_stack(fields)[p[:,1]<ceiling].astype('f').view('V'+str(4*sum(x.shape[1] for x in fields))).ravel().tolist())
    reference=body(a)
    assert reference==body(b), (path,'changed body')
    report={'file':path.as_posix(),'identical_meshes':common,'identical_joints':len(b.bones),
            'identical_body_vertices':len(reference),'body_cutoff_m':round(float(ceiling),4)}
    for name in ['NeckJoin','HeadPR5']:
        t=b.faces(name)
        xyz=b.attr(name)
        f=xyz[t].astype(float)
        area=np.linalg.norm(np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0]),axis=1)
        assert np.isfinite(f).all() and (area>0).all()
        report[name+'_triangles']=len(t)
    from scipy.spatial import cKDTree
    join=b.attr('NeckJoin')
    for name in ['Dermis','HeadPR5']:
        distance,indices=cKDTree(b.attr(name)).query(join)
        match=distance<1.e-6
        assert match.sum()>=40
        def weights(n,rows):
            j=b.attr(n,'JOINTS_0')[rows]
            w=b.attr(n,'WEIGHTS_0')[rows]
            out=np.zeros((len(j),len(b.bones)))
            np.add.at(out,(np.arange(len(j))[:,None],j),w)
            return out
        assert np.allclose(weights('NeckJoin',match),weights(name,indices[match]),atol=.000001)
        report[name+'_matched_vertices']=int(match.sum())
        dots=np.sum(b.attr('NeckJoin','NORMAL')[match]*b.attr(name,'NORMAL')[indices[match]],axis=1)
        report[name+'_median_normal_dot']=round(float(np.median(dots)),5)
    obj=next(m for m in b.doc['meshes'] if m['name']=='HeadPR5')
    shapes=dict(zip(obj['extras']['targetNames'],b.meshes['HeadPR5']['targets']))
    assert set(shapes)=={'Blink','Smile','Round','Wide','Open','Brow'}
    old_skin=next(m for m in a.doc['meshes'] if m['name']=='Dermis')
    old_shapes=dict(zip(old_skin['extras']['targetNames'],a.meshes['Dermis']['targets']))
    report['max_displacements_mm']={}
    report['reference_displacements_mm']={}
    # Confirm motion directions against the host muscle targets. The scanned
    # surface has a different rest shape, so its travel is allowed to differ.
    def directions(d):
        return dict(Blink=(d[:,1].min()<-5 and d[:,1].max()>2),
                    Open=d[:,1].min()<-10,Smile=d[:,1].max()>3,
                    Wide=(d[:,0].max()>2 and d[:,0].min()<-2),
                    Round=d[:,2].max()>3,Brow=d[:,1].max()>3)
    for name,attr in shapes.items():
        v=b.read(attr['POSITION'])*1000
        report['max_displacements_mm'][name]=round(float(np.max(np.linalg.norm(v,axis=1))),3)
        assert np.isfinite(v).all() and np.max(np.linalg.norm(v,axis=1))>.5
        base_delta=a.read(old_shapes[name]['POSITION'])*1000
        report['reference_displacements_mm'][name]=round(float(np.max(np.linalg.norm(base_delta,axis=1))),3)
        assert directions(base_delta)[name] and directions(v)[name], (path,name)
    return report


if __name__=='__main__':
    files=['motion.ts','articulation.ts','seating.ts','capture.ts','turntable.ts','camera.ts','room.ts','desk.ts']
    for name in files:
        path=Path('src/components/seminar')/name
        assert path.read_bytes().replace(b'\r\n',b'\n')==old(path),name
    data={'baseline':revision,'unchanged_files':files,'models':[]}
    for role in roles:
        for tier in ('','mobile'):
            model=compare(Path('public/anatomy')/tier/(role+'.glb'))
            print(model['file'],model['HeadPR5_triangles'],model['HeadPR5_median_normal_dot'])
            data['models'].append(model)
    Path('deliverables/anatomy/head-check.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
