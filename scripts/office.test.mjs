import assert from 'node:assert/strict'
import test from 'node:test'
import { createServer } from 'vite'
import { Group, ImageLoader, Scene, ShaderChunk, Texture, TextureLoader } from 'three'
import { readFileSync } from 'node:fs'
import { runInNewContext } from 'node:vm'

const bytes = path => readFileSync(new URL('../public/'+path,import.meta.url))
const office = file => bytes('office/'+file)
function glb(file) {
  const buffer=office(file+'.glb')
  assert.equal(buffer.toString('ascii',0,4),'glTF')
  assert.equal(buffer.readUInt32LE(8),buffer.length)
  const end=20+buffer.readUInt32LE(12)
  const json=JSON.parse(buffer.toString('utf8',20,end))
  return {json,binary:buffer.subarray(end+8)}
}

function size(file, folder = 'office'){
  const data=bytes(folder+'/'+file+'.webp')
  assert.equal(data.toString('ascii',8,12),'WEBP')
  const f=data.indexOf('VP8 ')
  assert.ok(f>=12)
  return [data.readUInt16LE(f+14)&16383,data.readUInt16LE(f+16)&16383]
}

test('咨询室几何体合批，Draco 可解码且全部顶点都有光照 UV',async()=>{
  const {json,binary}=glb('shell')
  assert.equal(json.meshes.length,1)
  assert.equal(json.meshes[0].primitives.length,1)
  const init=runInNewContext(bytes('draco/draco_wasm_wrapper.js')+'\nDracoDecoderModule',{console})
  const api=await init({wasmBinary:bytes('draco/draco_decoder.wasm')})
  const decoder=new api.Decoder(), mesh=new api.Mesh()
  const prim=json.meshes[0].primitives[0]
  const ext=prim.extensions.KHR_draco_mesh_compression
  const view=json.bufferViews[ext.bufferView]
  const start=view.byteOffset??0
  try {
    assert.ok(decoder.DecodeArrayToMesh(binary.subarray(start,start+view.byteLength),view.byteLength,mesh).ok())
    assert.ok(mesh.num_faces()>0 && mesh.num_faces()<25000)
    const uv=decoder.GetAttributeByUniqueId(mesh,ext.attributes.TEXCOORD_0)
    assert.equal(uv.num_components(),2)
    assert.equal(mesh.num_points(),json.accessors[prim.attributes.TEXCOORD_0].count)
    assert.deepEqual(glb('chair').json.nodes.map(n=>n.name),['Bentwood'])
  } finally { api.destroy(mesh);api.destroy(decoder) }
})

for (const mode of ['day','night']) test(mode+' 单套移动场景不超过 1 MiB，反射图覆盖 16 个全景采样位',()=>{
  assert.deepEqual(size(mode+'-views'),[4*256,4*128])
  assert.deepEqual(size(mode+'-probe'),[768,384])
  assert.deepEqual(size(mode+'-small'),[1536,1536])
  assert.deepEqual(size(mode),[3072,3072])
  const files=['campus.webp','chair.glb','shell.glb',mode+'-small.webp',mode+'-views.webp',mode+'-probe.webp']
  const surfaces = ['cloth','rug','oak-512','oak-detail-512']
  const total = files.reduce((sum,name)=>sum+office(name).length,0)
    + surfaces.reduce((sum,name)=>sum+bytes('surfaces/'+name+'.webp').length,0)
  assert.ok(total < 1024*1024, mode + ': ' + total + ' bytes')
})

test('桌面与移动材质图尺寸匹配，Three.js 分别读取红色高度和绿色粗糙度', () => {
  for (const side of [512,1024]) {
    for (const prefix of ['oak-', 'oak-detail-']) {
      assert.deepEqual(size(prefix+side, 'surfaces'), [side,side])
    }
  }
  for (const name of ['cloth','rug']) assert.deepEqual(size(name,'surfaces'), [256,256])
  assert.match(ShaderChunk.bumpmap_pars_fragment, /texture2D\(\s*bumpMap,[^)]+\)\.[xr]/)
  assert.match(ShaderChunk.roughnessmap_fragment, /texelRoughness\.[gy]/)
})

test('切换日夜时只提交最新的完整光照，释放失败、过期和退出后的贴图', async t => {
  const server = await createServer({
    server: {middlewareMode:true, watch:null, hmr:false},
    optimizeDeps: {noDiscovery:true},
  })
  t.after(() => server.close())
  const {createSeminarRoom} = await server.ssrLoadModule('/src/components/seminar/room.ts')
  const pending = []
  const released = []
  const lighting = []
  t.mock.method(ImageLoader.prototype, 'loadAsync', async () => ({}))
  t.mock.method(TextureLoader.prototype, 'loadAsync', url => {
    const texture = new Texture()
    texture.addEventListener('dispose', () => released.push(texture))
    if (url.endsWith('campus.webp')) return Promise.resolve(texture)
    return new Promise((resolve, reject) => {
      pending.push({texture, finish: () => resolve(texture), reject})
    })
  })
  const scene = new Scene()
  const room = createSeminarRoom(scene, true, dark => lighting.push(dark))
  const flush = () => new Promise(resolve => setImmediate(resolve))
  const batch = () => {
    assert.equal(pending.length, 3)
    return pending.splice(0)
  }
  room.setNight(false)
  const day = batch()
  room.setNight(true)
  const night = batch()
  night.forEach(item => item.finish())
  await flush()
  assert.equal(scene.environment, night[1].texture)
  day.forEach(item => item.finish())
  await room.mount(new Group())
  assert.deepEqual(lighting, [true])
  assert.deepEqual(released, day.map(item => item.texture))

  const warning = t.mock.method(console, 'warn', () => {})
  room.setNight(false)
  const failed = batch()
  failed[0].finish()
  failed[1].reject(new Error('missing probe'))
  failed[2].finish()
  await flush()
  assert.equal(warning.mock.callCount(), 1)
  assert.equal(scene.environment, night[1].texture)
  assert.deepEqual(lighting, [true])
  assert.deepEqual(released.slice(-2), [failed[0].texture, failed[2].texture])

  room.setNight(false)
  const retry = batch()
  retry.forEach(item => item.finish())
  await flush()
  assert.deepEqual(lighting, [true,false])
  assert.equal(scene.environment, retry[1].texture)
  assert.deepEqual(released.slice(-3), night.map(item => item.texture))
  room.setNight(true)
  const last = batch()
  room.dispose()
  room.dispose()
  room.setNight(false)
  assert.equal(pending.length, 0)
  last.forEach(item => item.finish())
  await flush()
  assert.equal(scene.environment, null)
  assert.deepEqual(lighting, [true,false])
  assert.equal(new Set(released).size, 15) // 14 successful texture loads plus the campus backdrop
  assert.equal(released.length, 15)
})
