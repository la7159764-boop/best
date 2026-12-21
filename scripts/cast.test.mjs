import { after, test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { runInNewContext } from 'node:vm'
import { createServer } from 'vite'
import { Bone, Box3, BufferGeometry, Group, MeshStandardMaterial, Skeleton, SkinnedMesh, Vector3 } from 'three'

const root = new URL('../public/',import.meta.url)
const read = path => readFileSync(new URL(path,root))
const server = await createServer({server:{middlewareMode:true,watch:null,hmr:false},optimizeDeps:{noDiscovery:true}})
after(()=>server.close())
const { createParticipant } = await server.ssrLoadModule('/src/components/seminar/participant.ts')
const { seatPath, strideFoot } = await server.ssrLoadModule('/src/components/seminar/seating.ts')
const layouts = JSON.parse(readFileSync(new URL('../src/services/cast.json',import.meta.url)))
const models = ['student-m','student-f','teacher-m','teacher-f']

function readGlb(path) {
  const bytes = read('models/'+path+'.glb')
  assert.equal(bytes.readUInt32LE(8), bytes.length)
  const end = bytes.readUInt32LE(12)+20
  const gltf = JSON.parse(bytes.toString('utf8',20,end))
  function view(id) {
    const {byteLength,byteOffset=0} = gltf.bufferViews[id]
    return bytes.subarray(end+8+byteOffset,end+8+byteOffset+byteLength)
  }
  return {gltf,view}
}

function template(gltf) {
  // Build the actual exported bone hierarchy, without substituting a fixture rig.
  const mesh = new SkinnedMesh(new BufferGeometry(),new MeshStandardMaterial())
  const pos=gltf.accessors[gltf.meshes[0].primitives[0].attributes.POSITION]
  mesh.geometry.boundingBox=new Box3(new Vector3(...pos.min),new Vector3(...pos.max))
  const skin = gltf.skins[0]
  const nodes = gltf.nodes.map((n,i)=>{
    const obj = skin.joints.includes(i)? new Bone() : n.mesh===0 ? mesh : new Group()
    obj.name=n.name
    if(n.rotation)obj.quaternion.fromArray(n.rotation)
    if(n.translation)obj.position.fromArray(n.translation)
    if(n.scale)obj.scale.fromArray(n.scale)
    return obj
  })
  for (const [i,n] of gltf.nodes.entries()) for (const child of n.children??[]) nodes[i].add(nodes[child])
  const body = new Group()
  for (const i of gltf.scenes[0].nodes) body.add(nodes[i])
  body.updateMatrixWorld(true)
  mesh.bind(new Skeleton(skin.joints.map(i=>nodes[i])))
  return body
}

function checkCampus({gltf,view},part,key) {
  const mobile = key.startsWith('mobile/')
  const sourceFaces = {'student-f':198022,'student-m':136034,'teacher-f':114082,'teacher-m':116480}
  const skin = gltf.skins[0]
  assert.equal(skin.joints.length,16)
  const attr = (id,T) => {
    const a=gltf.accessors[id], b=view(a.bufferView)
    return new T(b.buffer,b.byteOffset,b.length/T.BYTES_PER_ELEMENT)
  }
  const ids=attr(part.indices,Uint32Array)
  const count=gltf.accessors[part.attributes.POSITION].count
  if(mobile) assert.ok(ids.length/3>=34900 && ids.length/3<=35000)
  else assert.equal(ids.length/3,sourceFaces[key])
  for(const name of ['POSITION','NORMAL','TEXCOORD_0','JOINTS_0','WEIGHTS_0']){
    const id=part.attributes[name]
    assert.equal(gltf.accessors[id].count,count)
    const data=attr(id,name==='JOINTS_0'?Uint8Array:Float32Array)
    assert.ok(data.every(Number.isFinite))
    if(name==='JOINTS_0') assert.ok(data.every(j=>j<16))
    if(name==='WEIGHTS_0') for(let i=0;i<data.length;i+=4)
      assert.ok(Math.abs(data[i]+data[i+1]+data[i+2]+data[i+3]-1)<.0001)
  }
  assert.ok(ids.every(i=>i<count))
  for(let i=0;i<ids.length;i+=3)
    assert.ok(ids[i]!==ids[i+1] && ids[i+1]!==ids[i+2] && ids[i]!==ids[i+2])
  const m=gltf.materials[part.material], pbr=m.pbrMetallicRoughness
  for(const tex of [m.normalTexture,pbr.baseColorTexture,pbr.metallicRoughnessTexture]){
    const png=view(gltf.images[gltf.textures[tex.index].source].bufferView)
    assert.equal(png.readUInt32BE(16),mobile?1024:2048)
    assert.equal(png.readUInt32BE(20),mobile?1024:2048)
  }
}

test('37 个画像全部映射到四套新骨架，手机和桌面网格都可实际解码',async t=>{
  const init = runInNewContext(read('draco/draco_wasm_wrapper.js')+'\nDracoDecoderModule',{console})
  const draco = await init({wasmBinary:read('draco/draco_decoder.wasm')})
  const decoder = new draco.Decoder()
  t.after(()=>draco.destroy(decoder))
  assert.equal(Object.keys(layouts).length,37)
  assert.deepEqual(new Set(Object.values(layouts).map(p=>p.model)),new Set(models))
  for(const [name,{model,cloth}] of Object.entries(layouts)){
    assert.equal(model.split('-')[0], /^stu/i.test(name)?'student':'teacher')
    assert.equal(cloth.length,3)
  }
  for(const key of [...models,...models.map(m=>'mobile/'+m),'rodin-studio']){
    const {gltf,view}=readGlb(key)
    for (const part of gltf.meshes.flatMap(m=>m.primitives)){
      if(key!=='rodin-studio'){
        checkCampus({gltf,view},part,key)
        continue
      }
      const {bufferView}=part.extensions.KHR_draco_mesh_compression
      const data = view(bufferView)
      const geom = new draco.Mesh()
      try{
        assert.ok(decoder.DecodeArrayToMesh(data,data.length,geom).ok(),key)
        const material=gltf.materials[part.material]
        const map = gltf.textures[material.pbrMetallicRoughness.baseColorTexture.index]
        assert.ok(view(gltf.images[map.source].bufferView).length>1000)
      }finally{draco.destroy(geom)}
    }
  }
})

test('Hyper3D 展品与曲木椅均有来源记录，展品位置留出圆桌通道',()=>{
  const {gltf}=readGlb('rodin-studio')
  const sources=JSON.parse(read('models/rodin-sources.json'))
  assert.deepEqual(gltf.nodes.map(n=>n.name).sort(),Object.keys(sources.objects).sort())
  for(const node of gltf.nodes){
    assert.match(sources.objects[node.name].model,/rodin-hyper3d/)
    if(node.name!=='Bentwood') assert.ok(node.translation[2]<-2)
  }
})

for(const model of models) test(model+' 真人起坐轨迹区分去回，椅子与双脚独立',()=>{
  const {gltf}=readGlb(model)
  const rig=createParticipant(template(gltf),model,[1,1,1])
  const locate = name => rig.object.getObjectByName(name).getWorldPosition(new Vector3())
  const position = fraction => {
    rig.pose(fraction)
    rig.object.updateMatrixWorld(true)
    return locate('hips')
  }
  const ankleY = ['foot_L','foot_R'].map(n=>locate(n).y-gltf.accessors[0].min[1]*rig.object.scale.y)
  function checkDesk(p) {
    for(const side of ['L','R']) {
      const wrist=locate('hand_'+side)
      if(Math.hypot(.975-wrist.z,wrist.x)<.755)assert.ok(wrist.y>.785, side+' 手腕穿过桌面 '+p)
    }
  }
  const height=position(.37).y
  const scale=rig.object.scale.x
  const frames=[]
  let handAtContact = 0
  let minWrist = 10
  let maxLead = 0
  let worst=0, previous
  for(let i=0;i<=100;i++){
    const p=i/100, hip=position(p), path=seatPath(p)
    checkDesk(p)
    frames.push(hip)
    if(i>=48 && i<=65) {
      const wrists = ['hand_R','hand_L'].map(locate)
      assert.ok(wrists.every(v=>v.z < .17),'下沉时手腕提前向前伸出')
      minWrist=Math.min(minWrist,...wrists.map(v=>v.y))
    }
    if(i>=69 && i<=84) maxLead=Math.max(maxLead,Math.abs(locate('hand_L').y-locate('hand_R').y))
    if (i===66) handAtContact = locate('hand_R').y
    assert.equal(rig.object.scale.x,scale)
    if(previous)assert.ok(hip.distanceTo(previous)<.05)
    previous=hip
    for(const [index,side] of ['L','R'].entries()){
      const sign=index? -1:1
      const goal=strideFoot(p,sign,new Vector3())
      goal.x+=sign*(.103-.025*path.sit)
      goal.y+=ankleY[index]+.003
      goal.z+=.023*path.sit+.202*path.tuck
      worst=Math.max(worst,locate('foot_'+side).distanceTo(goal))
      const knee=locate('shin_'+side)
      assert.ok(knee.y<.69)
    }
  }
  assert.ok(height-frames.at(-1).y>.16)
  assert.ok(seatPath(.37).chair<seatPath(1).chair-.30)
  assert.ok(maxLead>.04 && minWrist<.69, '双手应先自然下垂，坐稳后错开抬起')
  assert.ok(locate('hand_R').z>.18 && locate('hand_L').z>.18)
  assert.ok(handAtContact < .72, "落座前手臂已提前摆到桌面")
  assert.ok(worst<.001, '足部目标最大误差 '+worst)
  for(let i=100;i>=0;i--){
    const p=i/100
    const pose=rig.pose(p,true)
    rig.object.updateMatrixWorld(true)
    if (p===1 || p===.38) assert.ok(locate('hips').distanceTo(frames[i])<1e-6)
    if (p===.61) assert.ok(locate('hips').distanceTo(frames[i])>.012)
    for(const [index,side] of ['L','R'].entries()){
      const sign=index?-1:1
      const goal=strideFoot(p,sign,new Vector3(),true)
      goal.x+=sign*(.103-.025*pose.sit)
      goal.y+=ankleY[index]+.003
      goal.z+=.023*pose.sit+.202*pose.tuck
      assert.ok(locate('foot_'+side).distanceTo(goal)<.001)
    }
    if (p<.08) assert.ok(pose.yaw>3)
    assert.equal(rig.object.scale.x,scale)
    checkDesk(p)
  }
})
