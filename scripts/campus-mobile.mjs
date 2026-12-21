// PR #5 uses tightly packed attributes, one skinned mesh and three PNG maps.
import { MeshoptSimplifier as mesh } from 'three/addons/libs/meshopt_simplifier.module.js'
import { readFileSync, writeFileSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import assert from 'node:assert/strict'

await mesh.ready
for (const role of ['student-f','student-m','teacher-f','teacher-m']) {
  const file = readFileSync('public/models/'+role+'.glb')
  const end = 20+file.readUInt32LE(12)
  const doc = JSON.parse(file.toString('utf8',20,end))
  const blocks = doc.bufferViews.map(({byteOffset=0,byteLength,byteStride})=>{
    assert(!byteStride)
    return file.subarray(end+8+byteOffset,end+8+byteOffset+byteLength)
  })
  const [prim] = doc.meshes[0].primitives
  const typed = (i,T) => {
    const a=doc.accessors[i]
    assert(!a.byteOffset)
    const b=blocks[a.bufferView]
    return new T(b.buffer,b.byteOffset,b.length/T.BYTES_PER_ELEMENT)
  }
  const pos=typed(prim.attributes.POSITION,Float32Array)
  const normals=typed(prim.attributes.NORMAL,Float32Array)
  const uv=typed(prim.attributes.TEXCOORD_0,Float32Array)
  const attr=new Float32Array(pos.length/3*5)
  for(let i=0;i<pos.length/3;i++){
    attr.set(normals.subarray(i*3,i*3+3),i*5)
    attr.set(uv.subarray(i*2,i*2+2),i*5+3)
  }
  // The exporter splits smooth normals even inside continuous UV islands.
  // Weld only matching UVs and skin weights. Never collapse across an atlas seam.
  const same=new Map(), weld=new Uint32Array(pos.length/3)
  const joints=typed(prim.attributes.JOINTS_0,Uint8Array)
  const weights=typed(prim.attributes.WEIGHTS_0,Float32Array)
  for(let i=0;i<weld.length;i++){
    const key=[...pos.subarray(3*i,3*i+3),...uv.subarray(2*i,2*i+2),
      ...joints.subarray(4*i,4*i+4),...weights.subarray(4*i,4*i+4)].join(',')
    if(!same.has(key))same.set(key,i)
    weld[i]=same.get(key)
  }
  for(let i=0;i<weld.length;i++){
    const v=weld[i]
    if(v!==i) for(let k=0;k<3;k++)normals[3*v+k]+=normals[3*i+k]
  }
  for(let i=0;i<weld.length;i++){
    const v=3*i
    const len=Math.hypot(normals[v],normals[v+1],normals[v+2])
    if(len>1e-6)for(let k=0;k<3;k++)attr[5*i+k]=normals[v+k]/=len
  }
  const welded=typed(prim.indices,Uint32Array).map(i=>weld[i])
  // Preserve the original eyelid, mouth, nose and glasses silhouettes.
  const face=Uint8Array.from(weld,(_,i)=>Number(Math.abs(pos[3*i])<.079 &&
    pos[3*i+1]>1.035 && pos[3*i+1]<1.185 && pos[3*i+2]>.008))
  const [indices,error]=mesh.simplifyWithAttributes(welded,
    pos,3,attr,5,[.002,.002,.002,.015,.015],face,35000*3,.012,['Sparse'])
  const [remap,count]=mesh.compactMesh(indices)
  for(const i of Object.values(prim.attributes)){
    const a=doc.accessors[i], src=blocks[a.bufferView], stride=src.length/a.count
    const dst=Buffer.alloc(count*stride)
    for(let j=0;j<a.count;j++) if(remap[j]<count)
      src.copy(dst,remap[j]*stride,j*stride,(j+1)*stride)
    a.count=count
    blocks[a.bufferView]=dst
  }
  const a=doc.accessors[prim.indices]
  a.count=indices.length
  blocks[a.bufferView]=Buffer.from(indices.buffer,indices.byteOffset,indices.byteLength)
  const coords=typed(prim.attributes.POSITION,Float32Array)
  const bounds=doc.accessors[prim.attributes.POSITION]
  for(let k=0;k<3;k++){
    bounds.min[k]=Infinity; bounds.max[k]=-Infinity
    for(let i=k;i<coords.length;i+=3){
      bounds.min[k]=Math.min(bounds.min[k],coords[i])
      bounds.max[k]=Math.max(bounds.max[k],coords[i])
    }
  }
  for(const {bufferView:i} of doc.images){
    blocks[i]=execFileSync('magick',['png:-','-resize','1024x1024','-strip','png:-'],
      {input:blocks[i],maxBuffer:8<<20})
  }
  let offset=0
  blocks.forEach((b,i)=>{
    Object.assign(doc.bufferViews[i],{byteOffset:offset,byteLength:b.length})
    offset+=Math.ceil(b.length/4)*4
  })
  doc.buffers[0].byteLength=offset
  const json=Buffer.from(JSON.stringify(doc)), size=Math.ceil(json.length/4)*4
  const out=Buffer.alloc(28+size+offset)
  file.copy(out,0,0,20)
  out.writeUInt32LE(out.length,8); out.writeUInt32LE(size,12)
  out.fill(32,20,20+size); json.copy(out,20)
  out.writeUInt32LE(offset,20+size); out.write('BIN\0',24+size)
  blocks.forEach((b,i)=>b.copy(out,28+size+doc.bufferViews[i].byteOffset))
  writeFileSync('public/models/mobile/'+role+'.glb',out)
  console.log(role,count,indices.length/3,error,out.length)
}
