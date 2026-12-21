// Generate an offline, skinned 100x master without shipping a half-gigabyte
// mesh to every browser. Run from repository root with Node 22.12+.
import { readFileSync, mkdirSync, openSync, writeFileSync, closeSync, renameSync } from 'node:fs'
import assert from 'node:assert/strict'
import { join } from 'node:path'

const root = process.argv[2] || 'artifacts/masters'
const read = file => readFileSync('public/'+file)
const names = ['POSITION','NORMAL','TEXCOORD_0','JOINTS_0','WEIGHTS_0']
const sizes = [3,3,2,4,4]
const n = 10

function decode(json, binary, primitive) {
  const readAttr = (id, Type) => {
    const a = json.accessors[id], v = json.bufferViews[a.bufferView]
    assert(!v.byteStride && !a.sparse)
    assert.equal(a.componentType,Type===Uint8Array?5121:Type===Uint32Array?5125:5126)
    return new Type(binary.buffer,binary.byteOffset+(v.byteOffset||0)+(a.byteOffset||0),
      a.count*({SCALAR:1,VEC2:2,VEC3:3,VEC4:4}[a.type]))
  }
  const src = names.map(name=>readAttr(primitive.attributes[name],name==='JOINTS_0'?Uint8Array:Float32Array))
  return {src,indices:readAttr(primitive.indices,Uint32Array)}
}

function subdivide({src,indices}, jointCount) {
  const [pos, normals, uv, joints, weights] = src
  const count = pos.length/3
  const faces = indices.length/3
  const edges = new Map()
  const edgeKey = (a,b) => Math.min(a,b)*count+Math.max(a,b)
  // Match curvature at UV seams while keeping split UVs and shading normals.
  const sums = new Map(), shared = []
  for(let i=0;i<count;i++){
    const key = pos[i*3]+','+pos[i*3+1]+','+pos[i*3+2]
    if(!sums.has(key)) sums.set(key,[0,0,0])
    const v = sums.get(key)
    for(let k=0;k<3;k++) v[k]+=normals[i*3+k]
    shared.push(v)
  }
  for(const v of sums.values()){
    const len=Math.hypot(...v)||1
    for(let k=0;k<3;k++) v[k]/=len
  }
  for(let i=0;i<indices.length;i+=3){
    for(let k=0;k<3;k++) edges.set(edgeKey(indices[i+k],indices[i+(k+1)%3]),0)
  }
  const length=count+edges.size*(n-1)+faces*(n-1)*(n-2)/2
  // Normalize source skin weights and normals before interpolation.
  for(let i=0;i<count;i++){
    const m=i*4, sum=weights[m]+weights[m+1]+weights[m+2]+weights[m+3]
    assert.ok(sum>0)
    for(let k=m;k<m+4;k++) weights[k]/=sum
    const norm=Math.hypot(normals[3*i],normals[3*i+1],normals[3*i+2])
    if(norm>0) for(let k=3*i;k<3*i+3;k++) normals[k]/=norm
  }
  const out=sizes.map((size,i)=>i===3?new Uint8Array(length*size):new Float32Array(length*size))
  const [p,no,tex,bones,w] = out
  src.forEach((attr,i)=>out[i].set(attr))
  const idx=new Uint32Array(indices.length*n*n)
  const mix=new Float64Array(jointCount), used=new Uint8Array(12)
  let next=count, cursor=0
  function vertex(a,b,c,x,y,z){
    const id=next++, offset=id*3
    let usedCount=0
    for(let k=0;k<3;k++){
      p[offset+k]=x*pos[a*3+k]+y*pos[b*3+k]+z*pos[c*3+k]
      no[offset+k]=x*normals[a*3+k]+y*normals[b*3+k]+z*normals[c*3+k]
    }
    const norm=Math.hypot(no[offset],no[offset+1],no[offset+2])
    for(let k=0;k<3;k++) no[offset+k]=norm>1e-6?no[offset+k]/norm:normals[a*3+k]
    for(let k=0;k<2;k++) tex[id*2+k]=x*uv[a*2+k]+y*uv[b*2+k]+z*uv[c*2+k]
    // Phong tessellation: blend tangent-plane projections; cap overshoot
    // on long, narrow clothing triangles at 0.6 mm.
    let dx=0,dy=0,dz=0
    for(let t=0;t<3;t++){
      const v=t===0?a:t===1?b:c, f=t===0?x:t===1?y:z
      if(!f) continue
      const normal=shared[v]
      let dot=0
      for(let k=0;k<3;k++) dot+=(pos[v*3+k]-p[offset+k])*normal[k]
      dx+=normal[0]*dot*f; dy+=normal[1]*dot*f; dz+=normal[2]*dot*f
      for(let k=v*4;k<v*4+4;k++){
        if(weights[k]<=0) continue
        const joint=joints[k]
        if(mix[joint]===0) used[usedCount++]=joint
        mix[joint]+=weights[k]*f
      }
    }
    const scale=Math.min(.55,.0006/(Math.hypot(dx,dy,dz)||1))
    p[offset]+=dx*scale; p[offset+1]+=dy*scale; p[offset+2]+=dz*scale
    let sum=0
    for(let k=0;k<Math.min(4,usedCount);k++){
      let best=k
      for(let j=k+1;j<usedCount;j++) if(mix[used[j]]>mix[used[best]]) best=j
      const joint=used[best]
      used[best]=used[k]; used[k]=joint
      bones[id*4+k]=joint
      w[id*4+k]=mix[joint]; sum+=mix[joint]
    }
    if(!(sum>0)) throw Error('Missing joint weights')
    for(let k=0;k<4;k++) w[id*4+k]/=sum
    for(let k=0;k<usedCount;k++) mix[used[k]]=0
    return id
  }
  for(const key of edges.keys()){
    const a=Math.floor(key/count), b=key%count
    edges.set(key,next)
    for(let i=1;i<n;i++) vertex(a,b,a,(n-i)/n,i/n,0)
  }
  function edge(a,b,i){return edges.get(edgeKey(a,b))+(a<b?i:n-i)-1}
  const row=n+1, grid=new Uint32Array(row*row)
  for(let s=0;s<indices.length;s+=3){
    const a=indices[s],b=indices[s+1],c=indices[s+2]
    grid[0]=a;grid[n]=b;grid[n*row]=c
    for(let i=1;i<n;i++){
      grid[i]=edge(a,b,i);grid[i*row]=edge(a,c,i);grid[i*row+n-i]=edge(b,c,i)
      for(let j=1;j<n-i;j++) grid[i*row+j]=vertex(a,b,c,(n-i-j)/n,j/n,i/n)
    }
    for(let i=0;i<n;i++) for(let j=0;j<n-i;j++){
      const o=i*row+j
      idx[cursor++]=grid[o];idx[cursor++]=grid[o+1];idx[cursor++]=grid[o+row]
      if(j+i<n-1){idx[cursor++]=grid[o+1];idx[cursor++]=grid[o+row+1];idx[cursor++]=grid[o+row]}
    }
  }
  assert.equal(next,length);assert.equal(cursor,indices.length*100)
  return [...out,idx]
}

function build(key){
  const file=read('models/'+key+'.glb'), end=20+file.readUInt32LE(12)
  const json=JSON.parse(file.toString('utf8',20,end)),bin=file.subarray(end+8)
  const prim=json.meshes[0].primitives[0]
  const input=decode(json,bin,prim)
  const arrays=subdivide(input,json.skins[0].joints.length)
  const attributes = [...names.map(name=>prim.attributes[name]),prim.indices]
  const rewritten = new Set(attributes.map(id=>json.accessors[id].bufferView))
  assert.equal(rewritten.size,6)
  let total=0
  const blocks=[]
  function append(data,target){
    const view={buffer:0,byteOffset:total,byteLength:data.byteLength}
    if(target) view.target=target
    blocks.push(Buffer.from(data.buffer,data.byteOffset,data.byteLength))
    total+=data.byteLength
    if(total%4){blocks.push(Buffer.alloc(4-total%4));total+=4-total%4}
    return view
  }
  json.bufferViews=json.bufferViews.map((v,i)=>rewritten.has(i)?null:append(bin.subarray(v.byteOffset||0,(v.byteOffset||0)+v.byteLength),v.target))
  arrays.forEach((attr,i)=>{
    const acc=json.accessors[i===5?prim.indices:prim.attributes[names[i]]]
    const view=append(attr,i===5?34963:34962)
    if(i===0){
      json.bufferViews[acc.bufferView]=view
      acc.min=[Infinity,Infinity,Infinity];acc.max=[-Infinity,-Infinity,-Infinity]
      for(let j=0;j<attr.length;j++){
        acc.min[j%3]=Math.min(acc.min[j%3],attr[j]);acc.max[j%3]=Math.max(acc.max[j%3],attr[j])
      }
      assert.ok([...acc.min,...acc.max].every(Number.isFinite))
    }else json.bufferViews[acc.bufferView]=view
    acc.count=attr.length/(sizes[i]||1)
    acc.componentType=i===5?5125:i===3?5121:5126
    if(i===5){delete acc.min;delete acc.max}
  })
  json.buffers[0].byteLength=total
  let str=JSON.stringify(json)
  str+=' '.repeat((4-Buffer.byteLength(str)%4)%4)
  const header=Buffer.alloc(20),tail=Buffer.alloc(8)
  header.write('glTF');header.writeUInt32LE(2,4);header.writeUInt32LE(28+Buffer.byteLength(str)+total,8)
  header.writeUInt32LE(Buffer.byteLength(str),12);header.write('JSON',16)
  tail.writeUInt32LE(total);tail.write('BIN',4)
  const dest=join(root,key+'-100x.glb')
  const fd=openSync(dest+'.part','w')
  try{for(const block of [header,str,tail,...blocks])writeFileSync(fd,block)}finally{closeSync(fd)}
  renameSync(dest+'.part',dest)
  console.log(key,input.indices.length/3,arrays[5].length/3,arrays[0].length/3,total)
}
mkdirSync(join(root,'mobile'),{recursive:true})
for(const prefix of ['mobile/',''])for(const role of ['student-f','student-m','teacher-f','teacher-m'])build(prefix+role)
