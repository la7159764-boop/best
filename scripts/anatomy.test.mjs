import assert from 'node:assert/strict'
import { after, test } from 'node:test'
import { readFileSync } from 'node:fs'
import { Vector3 } from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { createServer } from 'vite'

const server=await createServer({server:{middlewareMode:true,watch:null,hmr:false,ws:false},optimizeDeps:{noDiscovery:true}})
after(()=>server.close())
const {createParticipant}=await server.ssrLoadModule('/src/components/seminar/participant.ts')
const {strideFoot}=await server.ssrLoadModule('/src/components/seminar/seating.ts')
const links=JSON.parse(readFileSync(new URL('../blender/articulations.json',import.meta.url)))
const cast=['student-f','student-m','teacher-f','teacher-m']
const segments=['L5','L4','L3','L2','L1',...Array.from({length:12},(_,i)=>'T'+(12-i)),
  'C7','C6','C5','C4','C3','C2','C1','head']

// Retain the real exported bind matrices, mesh indices and sparse morph targets.
// Images are checked separately because the Node runner has no browser decoder.
async function load(key){
  const file=readFileSync(new URL('../public/anatomy/'+key+'.glb',import.meta.url))
  const end=file.readUInt32LE(12)+20
  const json=JSON.parse(file.toString('utf8',20,end))
  assert.equal(file.readUInt32LE(8),file.length)
  assert.equal(json.skins.length,1)
  const joints=new Set(json.skins[0].joints.map(id=>json.nodes[id].name))
  assert.equal(joints.size,243)
  for(const row of links)assert.ok(joints.has(row.driver),row.driver)
  for(const image of json.images){
    const view=json.bufferViews[image.bufferView], start=end+8+(view.byteOffset??0)
    assert.ok(view.byteLength>256)
    assert.equal(file.toString('ascii',start+8,start+12),'WEBP')
  }
  for(const material of json.materials){
    if(material.name==='PR5'){
      assert.ok(material.normalTexture)
      assert.ok(material.pbrMetallicRoughness.baseColorTexture)
      assert.ok(material.pbrMetallicRoughness.metallicRoughnessTexture)
    }
    delete material.normalTexture
    delete material.pbrMetallicRoughness?.metallicRoughnessTexture
    delete material.pbrMetallicRoughness?.baseColorTexture
  }
  for(const field of ['images','textures','extensionsRequired','extensionsUsed'])delete json[field]
  const bytes=Buffer.from(JSON.stringify(json))
  assert.ok(bytes.length<=end-20)
  file.fill(32,20,end)
  bytes.copy(file,20)
  return (await new GLTFLoader().parseAsync(file.buffer.slice(file.byteOffset,file.byteOffset+file.byteLength),'')).scene
}

for(const role of cast)for(const prefix of ['','mobile/'])test(prefix+role+' 骨架、蒙皮、表情及起坐实测',async()=>{
  const template=await load(prefix+role)
  const actor=createParticipant(template,role,[1,1,1])
  const pieces={}
  actor.object.traverse(o=>{if(o.isSkinnedMesh)pieces[o.name]=o})
  for(const name of ['Dermis','Garment','HeadPR5','NeckJoin','Shoes','Teeth','Tongue']){
    const m=pieces[name]
    assert.ok(m,name)
    assert.equal(m.skeleton,pieces.Dermis.skeleton)
    const {skinWeight:w,skinIndex:j}=m.geometry.attributes
    assert.ok(j.array.every(i=>i<243))
    for(let i=0;i<w.count;i++)assert.ok(Math.abs(w.getX(i)+w.getY(i)+w.getZ(i)+w.getW(i)-1)<.0002)
  }
  assert.equal(pieces.HeadPR5.material.name,'PR5')
  assert.deepEqual(Object.keys(pieces.HeadPR5.morphTargetDictionary).sort(),['Blink','Brow','Open','Round','Smile','Wide'])
  const seam=pieces.NeckJoin
  const key=v=>[v.x,v.y,v.z].map(x=>Math.round(x*1e6)).join('/')
  const pairings=[]
  for(const target of [pieces.Dermis,pieces.HeadPR5]){
    const ids=new Map()
    const pos=target.geometry.attributes.position
    const v=new Vector3()
    for(let i=0;i<pos.count;i++)ids.set(key(v.fromBufferAttribute(pos,i)),i)
    const boundary=seam.geometry.attributes.position
    const start=pairings.length
    for(let j=0;j<boundary.count;j++){
      const i=ids.get(key(v.fromBufferAttribute(boundary,j)))
      if(i!=null) pairings.push([target,i,j])
    }
    assert.ok(pairings.length-start>=40,target.name+' seam is not connected')
  }
  const at=name=>pieces.Dermis.skeleton.getBoneByName(name.replace('.',''))
  for(let i=1;i<segments.length;i++)assert.equal(at(segments[i]).parent,at(segments[i-1]))
  const position=name=>at(name).getWorldPosition(new Vector3())
  const height=position('head').y
  const feet=['L','R'].map(side=>position('foot.'+side).y-pieces.Shoes.geometry.boundingBox.min.y+.003)
  let maxError=0, maxPalm=0, last
  for(const leaving of [false,true]) {
    last=undefined
    for(let i=0;i<=100;i++){
      const p=leaving?1-i/100:i/100
      const path=actor.pose(p,leaving)
      actor.object.updateMatrixWorld(true)
      const hands=[]
      for(const [sideIndex,side] of ['L','R'].entries()){
        const sign=sideIndex?-1:1
        const goal=strideFoot(p,sign,new Vector3(),leaving)
        goal.x+=sign*(.106-.017*path.sit)
        goal.z+=.023*path.sit+.202*path.tuck
        goal.y+=feet[sideIndex]
        maxError=Math.max(maxError,position('foot.'+side).distanceTo(goal))
        const wrist=position('wrist.'+side)
        if(Math.hypot(wrist.x,.975-wrist.z)<.755)assert.ok(wrist.y>.785,side+' wrist '+p+' '+wrist.y)
        const hand=position('finger5-1.'+side)
        if(last)maxPalm=Math.max(maxPalm,hand.distanceTo(last[sideIndex]))
        hands.push(hand)
      }
      last=hands
      if(p===1)assert.ok(position('head').y<height-.22)
    }
  }
  assert.ok(maxError<.001,'ankle '+maxError)
  assert.ok(maxPalm<.12,'palm '+maxPalm)
  actor.expression.set(.85,.2,.18,1)
  actor.pose(1)
  for(const [piece,key] of [['Dermis','Open'],['HeadPR5','Open'],['HeadPR5','Blink'],['Teeth','Open'],['NeckJoin','Open'],['Garment','UpperArm_L']]){
    const mesh=pieces[piece],idx=mesh.morphTargetDictionary[key]
    assert.ok(mesh.morphTargetInfluences[idx]>0,key)
    const delta=mesh.geometry.morphAttributes.position[idx].array
    assert.ok(delta.every(Number.isFinite))
    assert.ok(delta.some(x=>Math.abs(x)>.00001),piece+' '+key)
  }
  const a=new Vector3(), b=new Vector3()
  let separation=0
  for(const progress of [.15,.42,.65,.81,1]){
    for(const sign of [-1,1]){
      actor.head.rotation.y=sign*.47
      actor.neck.rotation.y=sign*.17
      actor.head.rotation.x=sign*.12
      actor.expression.set(.97,.42,.21,.86)
      actor.pose(progress)
      actor.object.updateMatrixWorld(true)
      for(const [target,i,j] of pairings){
        separation=Math.max(separation,seam.getVertexPosition(j,a).distanceTo(target.getVertexPosition(i,b)))
      }
    }
  }
  assert.ok(separation<.00001,role+' dynamic seam error in metres '+separation)
  assert.ok(!template.getObjectByName('Dermis').morphTargetInfluences.some(Boolean))
})
