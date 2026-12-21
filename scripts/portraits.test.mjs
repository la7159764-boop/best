import assert from 'node:assert/strict'
import { hash } from 'node:crypto'
import { readFileSync, readdirSync } from 'node:fs'
import test, { after } from 'node:test'
import { fileURLToPath } from 'node:url'
import { runInNewContext } from 'node:vm'
import { createServer } from 'vite'
import { h } from 'vue'
import { renderToString } from 'vue/server-renderer'

const assets = new URL('../public/', import.meta.url)
const read = path => readFileSync(new URL(path, assets))
const files = readdirSync(new URL('portraits/', assets))
const ids = files.filter(file => file.endsWith('.glb')).map(file => file.slice(0, -4))
const roleType = id => /^(stu-|STU\d)/.test(id) ? 'student' : 'teacher'
const imageUrl = id => `/demo/portraits/${id}.webp`

function readModel(path) {
  const data = read(path)
  assert.equal(data.toString('ascii', 0, 4), 'glTF', path)
  assert.equal(data.readUInt32LE(4), 2, path)
  assert.equal(data.readUInt32LE(8), data.length, path)
  const end = 20 + data.readUInt32LE(12)
  assert.equal(data.toString('ascii', 16, 20), 'JSON', path)
  assert.equal(data.toString('ascii', end + 4, end + 8), 'BIN\0', path)
  const gltf = JSON.parse(data.toString('utf8', 20, end))
  function view(index) {
    const { byteOffset = 0, byteLength } = gltf.bufferViews[index]
    return data.subarray(end + 8 + byteOffset, end + 8 + byteOffset + byteLength)
  }
  const skin = gltf.skins[gltf.nodes.find(node => node.mesh === 0).skin]
  const joints = skin.joints.map(index => gltf.nodes[index].name)
  const matrices = view(gltf.accessors[skin.inverseBindMatrices].bufferView)
  return { gltf, view, rig: { joints, matrices } }
}

for (const mobile of [false, true]) {
  test(mobile ? '37 个手机模型保留相同骨骼、颜色和约 2.4 万三角面' :
    '37 个高精度人物可用圆桌骨架驱动，Draco 解码后各超过 10 万个三角面', async t => {
    assert.equal(ids.length, 37)
    assert.equal(ids.filter(id => roleType(id) === 'student').length, 14)
    const sources = readdirSync(new URL('../blender/portraits/', import.meta.url))
    for (const id of ids) assert.ok(sources.includes(`${id}.blend`), `缺少 ${id} 的可编辑源文件`)
    const { rig } = readModel('models/white-person.glb')
    // 在 Node 中加载网页使用的同一套解码器，实际检查压缩数据。
    const init = runInNewContext(read('draco/draco_wasm_wrapper.js') + '\nDracoDecoderModule', { console })
    const draco = await init({ wasmBinary: read('draco/draco_decoder.wasm') })
    const decoder = new draco.Decoder()
    const colors = new draco.DracoUInt16Array()
    t.after(() => [colors, decoder].forEach(obj => draco.destroy(obj)))
    const models = new Set()
    for (const id of ids) {
      const model = readModel(`portraits/${mobile ? "mobile/" : ""}${id}.glb`)
      const { meshes, accessors } = model.gltf
      assert.deepEqual(model.rig, rig, id)
      assert.equal(meshes.length, 1, id)
      assert.equal(meshes[0].name, id)
      assert.equal(meshes[0].primitives.length, 1, id)
      const [part] = meshes[0].primitives
      assert.equal(part.mode ?? 4, 4, id)
      const { attributes, bufferView } = part.extensions.KHR_draco_mesh_compression
      const bytes = model.view(bufferView)
      const digest = hash('sha256', bytes)
      assert.ok(!models.has(digest), `${id} 的网格与其他角色重复`)
      models.add(digest)
      const mesh = new draco.Mesh()
      assert.ok(decoder.DecodeArrayToMesh(bytes, bytes.length, mesh).ok(), id)
      if (mobile) assert.ok(mesh.num_faces() >= 23_900 && mesh.num_faces() <= 24_100, id)
      else assert.ok(mesh.num_faces() > 100_000, `${id} 只有 ${mesh.num_faces()} 面`)
      assert.equal(accessors[part.indices].count, mesh.num_faces() * 3, id)
      for (const name of ['POSITION', 'NORMAL', 'COLOR_0', 'JOINTS_0', 'WEIGHTS_0']) {
        assert.equal(accessors[part.attributes[name]]?.count, mesh.num_points(), `${id} ${name}`)
        assert.ok(Number.isInteger(attributes[name]), `${id} ${name}`)
      }
      const color = decoder.GetAttributeByUniqueId(mesh, attributes.COLOR_0)
      assert.equal(color.num_components(), 4, id)
      assert.ok(decoder.GetAttributeUInt16ForAllPoints(mesh, color, colors), id)
      const palette = new Set()
      for (let i = 0; i < colors.size() && palette.size < 8; i += 4) {
        palette.add([colors.GetValue(i), colors.GetValue(i + 1), colors.GetValue(i + 2)].join())
      }
      assert.ok(palette.size >= 8, `${id} 缺少面部和服饰颜色`)
      draco.destroy(mesh)
    }
  })
}

test('每个模型对应独立的 640 × 640 WebP 头像', () => {
  const images = new Set()
  for (const id of ids) {
    const data = read(`portraits/${id}.webp`)
    assert.equal(data.toString('ascii', 0, 4), 'RIFF', id)
    assert.equal(data.readUInt32LE(4) + 8, data.length, id)
    assert.equal(data.toString('ascii', 8, 12), 'WEBP', id)
    const frame = data.indexOf('VP8 ')
    assert.ok(frame >= 12 && frame + 8 + data.readUInt32LE(frame + 4) <= data.length, id)
    assert.equal(data.readUInt16LE(frame + 14), 640, id)
    assert.equal(data.readUInt16LE(frame + 16), 640, id)
    images.add(hash('sha256', data))
  }
  assert.equal(images.size, ids.length, '存在重复头像')
})

const vite = await createServer({
  root: fileURLToPath(new URL('../', import.meta.url)),
  base: '/demo/',
  define: { localStorage: 'undefined' },
  server: { middlewareMode: true, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true },
  // 静态渲染只检查列表头像，跳过浏览器动画和整套图标。
  ssr: { noExternal: ['reicon-vue'] },
  plugins: [{
    name: 'portrait-list',
    enforce: 'pre',
    resolveId(id) { if (id === 'reicon-vue' || id === '../services/motion') return '\0static-list' },
    load(id) { if (id === '\0static-list') return 'export const reducedMotion = { matches: true }' },
  }],
})
after(() => vite.close())
const { avatarImage, portraitKey } = await vite.ssrLoadModule('/src/services/avatars.ts')
const { rolesForStage } = await vite.ssrLoadModule('/src/services/campusAppearance.ts')

test('角色、旧版别名与动态 ID 的头像和座位模型一致', () => {
  const aliases = { res: 'teacher-research', eng: 'teacher-engineering', 'teacher-mentor': 'TopicSupervisorAgent' }
  for (const id of [...ids, ...Object.keys(aliases)]) {
    const role = { id, type: roleType(id) }
    assert.equal(portraitKey(role), aliases[id] ?? id)
    assert.equal(avatarImage(role), imageUrl(aliases[id] ?? id))
  }
  for (const type of ['teacher', 'student']) {
    const keys = new Set()
    for (const id of ['新增角色/2026', '新增角色/2027', 'constructor']) {
      const key = portraitKey({ type, id })
      assert.ok(ids.includes(key))
      assert.equal(roleType(key), type)
      assert.equal(avatarImage({ type, id, name: '已改名' }), imageUrl(key))
      keys.add(key)
    }
    assert.ok(keys.size > 1, `${type} 的动态 ID 全部使用了同一张脸`)
  }
})

test('学生列表重新排序后，选择页、共用学生席和参考画像仍显示同一人', async () => {
  const { default: Accordion } = await vite.ssrLoadModule('/src/components/StudentAccordion.vue')
  const { STUDENT_PERSONAS } = await vite.ssrLoadModule('/src/services/personas.ts')
  const personas = [...STUDENT_PERSONAS].reverse()
  const html = await renderToString(h(Accordion, { personas, activeId: '' }))
  assert.deepEqual([...html.matchAll(/<img[^>]* src="([^"]+)"/g)].map(m => m[1]), personas.map(p => imageUrl(p.id)))
  const seat = Object.freeze({ id: 'stu-default', type: 'student' })
  for (const { id, background } of [...personas, { id: 'STU1-01', background: '套用参考学生画像：沈知夏' }]) {
    assert.equal(avatarImage(seat, background), imageUrl(id))
    assert.equal(portraitKey(rolesForStage([seat], background)[0]), id)
  }
  assert.equal(avatarImage({ ...seat, name: '沈知夏 · 参考' }), imageUrl('STU1-01'))
})

test('记录页和访谈使用相同的参考学生身份，并保留原始快照', async () => {
  const { displayRoles } = await vite.ssrLoadModule('/src/services/roleDisplay.ts')
  const seat = Object.freeze({ id: 'stu-default', name: '林同学', type: 'student' })
  const [reference] = displayRoles([seat], { 'stu-default': { name: '陈思语 · 参考' } })
  assert.equal(avatarImage(reference), imageUrl('STU0-04'))
  assert.equal(portraitKey(reference), 'STU0-04')
  assert.equal(avatarImage(seat), imageUrl('stu-research-eng'))
})
