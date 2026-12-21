import { after, test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { BufferAttribute, BufferGeometry, MeshStandardMaterial, ShaderLib, Texture } from 'three'
import { createServer } from 'vite'

const server = await createServer({
  server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  optimizeDeps: { noDiscovery: true },
})
after(() => server.close())
const { refineFaceSurface } = await server.ssrLoadModule('/src/components/seminar/faceSurface.ts')
const { bindFace, seatedLandmarks } = await server.ssrLoadModule('/src/components/seminar/face.ts')

function actorShader(model, seated = false) {
  const material = new MeshStandardMaterial()
  const textile = new Texture()
  const expression = bindFace(material, model, [1, 1, 1], textile, seated)
  const shader = { ...ShaderLib.standard, uniforms: {} }
  material.onBeforeCompile(shader)
  assert.equal(shader.uniforms.articulation.value, expression)
  assert.equal(shader.uniforms.textile.value, textile)
  return shader
}

test('皮肤粗糙度的局部响应为原来的十倍，亮斑与暗部均有上限', () => {
  // Read the constants emitted into the actual Three shader.
  const { fragmentShader } = actorShader('student-f')
  const [, base, bias, gain, low, high] = fragmentShader.match(
    /skinRoughness = ([\d.]+)-([\d.]+)\*centerZone\+clamp\(([\d.]+)\*variation,(-[\d.]+),([\d.]+)\)/
  ).map(Number)
  const response = (sample, zone) => base - bias * zone + Math.max(low, Math.min(high, sample * gain))
  for (const zone of [0, 0.5, 1]) {
    const slope = (response(.01, zone) - response(-.01, zone)) / .02
    assert.ok(Math.abs(slope / .08 - 10) < 1e-10)
    assert.ok(response(-1, zone) >= .36 && response(1, zone) <= .63)
  }
})

test('四套人物在蒙皮前记录坐标，光照前应用细节，并保留眼唇和织物', () => {
  for (const model of ['student-m', 'student-f', 'teacher-m', 'teacher-f']) {
    const { vertexShader, fragmentShader, uniforms } = actorShader(model)
    assert.ok(uniforms.faceReference.value.y > 1.6)
    assert.match(vertexShader, /bindPoint = position;[\s\S]+#include <skinning_vertex>/)
    assert.match(fragmentShader, /#include <normal_fragment_maps>[\s\S]+dermis\*gradient[\s\S]+#include <lights_physical_fragment>/)
    assert.match(fragmentShader, /dermis = complexion\*\(1\.-\.84\*feature\)/)
    assert.match(fragmentShader, /complexion\*headZone\*smoothstep/)
    assert.doesNotMatch(fragmentShader, /dermis\*headZone/)
    assert.match(fragmentShader, /poreFade = 1\.-smoothstep\(.+pixelSize\)/)
  }
})

test('seated actors retain their own eyes and protect hair from cloth tint', () => {
  for (const model of ['student-m', 'student-f', 'teacher-m', 'teacher-f']) {
    const { uniforms, fragmentShader } = actorShader(model, true)
    const { y, z } = uniforms.faceReference.value
    assert.ok(y > 1.07 && y < 1.10 && z > 1.13 && z < 1.16)
    assert.equal(uniforms.seatedRig.value, true)
    assert.match(fragmentShader, /if \(!seatedRig\)[\s\S]+eyeColor/)
    assert.match(fragmentShader, /fabric=garment\*\(1\.-warm\)\*\(1\.-hair\)/)
  }
})

test('四款模型两档眼唇修形不移动非面部顶点，位移小于 0.56 毫米', () => {
  for(const [role,ref] of Object.entries(seatedLandmarks)) for(const folder of ['','mobile/']){
    const file=readFileSync(new URL('../public/models/'+folder+role+'.glb',import.meta.url))
    const end=20+file.readUInt32LE(12)
    const doc=JSON.parse(file.toString('utf8',20,end))
    const prim=doc.meshes[0].primitives[0]
    const array=(i,Type)=>{
      const v=doc.bufferViews[doc.accessors[i].bufferView]
      return new Type(file.buffer,file.byteOffset+end+8+(v.byteOffset||0),v.byteLength/4)
    }
    const geometry=new BufferGeometry()
    const pos=array(prim.attributes.POSITION,Float32Array), before=pos.slice()
    const normal=array(prim.attributes.NORMAL,Float32Array)
    geometry.setAttribute('position',new BufferAttribute(pos,3))
    geometry.setAttribute('normal',new BufferAttribute(normal,3))
    geometry.setIndex(new BufferAttribute(array(prim.indices,Uint32Array),1))
    refineFaceSurface(geometry,ref,role==='teacher-m')
    let moved=0
    for(let i=0;i<pos.length;i+=3){
      const shift=Math.hypot(pos[i]-before[i],pos[i+1]-before[i+1],pos[i+2]-before[i+2])
      assert.ok(shift<.00056)
      if(!shift)continue
      moved++
      assert.ok(before[i+1]>ref[1]-.027 && before[i+1]<ref[2]+.024)
      assert.ok(Math.abs(Math.hypot(normal[i],normal[i+1],normal[i+2])-1)<.0001)
      if(role==='teacher-m')assert.ok(before[i+1]<ref[1]+.027)
    }
    assert.ok(moved>20,folder+role)
  }
})
