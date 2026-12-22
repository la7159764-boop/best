import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { createStudio, disposeModel } from './studio.mjs'
import cast from './cast.json'

const $ = selector => document.querySelector(selector)
const canvas = $('#model')
const notice = $('#notice')
const loader = new GLTFLoader()
const bounds = { span: 1, center: 0, bottom: 1 }
const view = { wire: false }
let index = 0, style = 'real', request = 0, pointer, studio
try {
  studio = createStudio(canvas, $('#ground'))
} catch (e) {
  notice.textContent = '预览需要 WebGL 2。你仍可下载模型。'
  console.error(e)
}

function draw() {
  studio?.render(view, bounds)
}
function frame(close = false) {
  const body = style === 'real'
  Object.assign(view, {
    x: 0, y: close ? (body ? 0.115 : 0.34) : 0.5,
    height: close ? (body ? 0.27 : 0.71) : 1.14,
    yaw: 0, pitch: 0, part: 'body', fit: !close,
  })
  draw()
}
const buttons = cast.map((actor, i) => {
  const button = document.createElement('button')
  const img = document.createElement('img')
  img.src = './portraits/' + actor.id + '.png'
  img.alt = ''
  const label = document.createElement('span')
  const name = document.createElement('b')
  name.textContent = actor.name.split(' · ')[0]
  label.append(name, actor.role_title)
  button.title = actor.name + '　' + actor.role_title
  button.append(img, label)
  button.onclick = () => select(i)
  $('aside').append(button)
  return button
})

async function select(i, mode = style) {
  const version = ++request
  index = (i + cast.length) % cast.length
  style = mode
  const actor = cast[index]
  for (const s of ['real', 'toon']) $('#' + s).setAttribute('aria-pressed', s === style)
  buttons.forEach((button, k) => button.setAttribute('aria-current', k === index))
  buttons[index].scrollIntoView({ block: 'nearest', inline: 'nearest' })
  $('section').dataset.style = style
  $('#number').textContent = String(index + 1).padStart(2, '0') + ' / ' + cast.length
  $('h1').textContent = actor.name.split(' · ')[0]
  $('#role').textContent = actor.role_title
  for (const ext of ['glb', 'blend']) {
    $('#' + ext).href = './aty-' + style + '/' + ext + '/' + actor.id + '.' + ext
  }
  if (!studio) return
  studio.clear()
  notice.textContent = '加载中…'
  try {
    const { scene } = await loader.loadAsync($('#glb').href)
    if (version !== request) return disposeModel(scene)
    scene.userData.bust = style === 'toon'
    studio.setModel(scene)
    frame()
    notice.textContent = ''
  } catch (e) {
    if (version !== request) return
    notice.textContent = '加载失败，请检查模型文件并重新选择角色。'
    console.error(e)
  }
}
$('#real').onclick = () => select(index, 'real')
$('#toon').onclick = () => select(index, 'toon')
$('#reset').onclick = canvas.ondblclick = () => frame()
$('#face').onclick = () => frame(true)
$('#wire').onclick = () => {
  view.wire = !view.wire
  $('#wire').setAttribute('aria-pressed', view.wire)
  draw()
}
canvas.onpointerdown = e => {
  if (!e.isPrimary) return
  canvas.setPointerCapture(e.pointerId)
  pointer = e
}
canvas.onlostpointercapture = () => { pointer = null }
canvas.onpointermove = e => {
  if (!pointer || pointer.pointerId !== e.pointerId) return
  view.yaw += (e.clientX - pointer.clientX) * 0.55
  view.pitch = Math.min(75, Math.max(-75, view.pitch + (e.clientY - pointer.clientY) * 0.4))
  pointer = e
  draw()
}
canvas.addEventListener('wheel', e => {
  e.preventDefault()
  view.height = Math.max(0.08, Math.min(3, view.height * Math.exp(e.deltaY * 0.001)))
  view.fit = false
  draw()
}, { passive: false })
window.addEventListener('keydown', e => {
  if (e.altKey || e.metaKey || e.ctrlKey || e.repeat) return
  if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
    e.preventDefault()
    select(index + (e.key === 'ArrowRight' ? 1 : -1))
  }
})
new ResizeObserver(draw).observe(canvas)
select(0)
