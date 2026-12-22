import {
  Box3, DoubleSide, Group, HemisphereLight, MathUtils, MeshBasicMaterial,
  NoToneMapping, OrthographicCamera, PMREMGenerator, Scene, SRGBColorSpace,
  Vector3, WebGLRenderer,
} from 'three'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'

export function disposeModel(model) {
  if (!model) return
  model.removeFromParent()
  const resources = new Set(), bitmaps = new Set()
  model.traverse(obj => {
    if (obj.geometry) resources.add(obj.geometry)
    if (obj.skeleton) resources.add(obj.skeleton)
    if (!obj.material) return
    for (const material of [obj.material].flat()) {
      resources.add(material)
      for (const texture of Object.values(material)) {
        if (!texture?.isTexture) continue
        resources.add(texture)
        if (texture.image?.close) bitmaps.add(texture.image)
      }
    }
  })
  for (const resource of resources) resource.dispose()
  for (const image of bitmaps) image.close()
}

// Measure the shoe contact patches from the bottom 2.2% of the geometry.
function contacts(model, center, height) {
  const p = new Vector3()
  const feet = [new Box3(), new Box3()]
  const floor = -height / 2
  model.traverseVisible(mesh => {
    if (!mesh.isMesh) return
    const box = new Box3().setFromObject(mesh)
    if (box.min.y - center.y > floor + height * .035) return
    const count = mesh.geometry.attributes.position.count
    for (let i = 0; i < count; i++) {
      mesh.getVertexPosition(i, p).applyMatrix4(mesh.matrixWorld).sub(center)
      if (p.y < floor + height * .022) feet[Number(p.x > 0)].expandByPoint(p)
    }
  })
  return feet.filter(box => !box.isEmpty()).map(box => {
    const p = box.getCenter(new Vector3())
    p.y = floor
    return { p, size: box.getSize(new Vector3()) }
  })
}

// A soft, screen-projected footprint keeps the ground visible even at exactly
// zero elevation, where a horizontal receiver collapses to a line in orthographic view.
function groundShadow(ctx, feet, camera, turn, height, pitch, yaw) {
  const { width: w, height: h } = ctx.canvas
  ctx.clearRect(0, 0, w, h)
  if (!feet.length || pitch < -.05) return
  const scale = h / (camera.top - camera.bottom)
  const lobe = (x, y, rx, ry, opacity) => {
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(Math.max(1, rx), Math.max(.75, ry))
    const gradient = ctx.createRadialGradient(0, 0, 0, 0, 0, 1)
    gradient.addColorStop(0, 'rgba(36,28,26,' + opacity + ')')
    gradient.addColorStop(.48, 'rgba(47,37,34,' + opacity * .52 + ')')
    gradient.addColorStop(1, 'rgba(58,49,43,0)')
    ctx.fillStyle = gradient
    ctx.fillRect(-1, -1, 2, 2)
    ctx.restore()
  }
  const project = p => {
    const v = p.clone().applyQuaternion(turn.quaternion)
    return [w / 2 + (v.x - camera.position.x) * scale, h / 2 - (v.y - camera.position.y) * scale]
  }
  const [cx, cy] = project(new Vector3(0, -height / 2, 0))
  const elevation = Math.max(0, Math.sin(pitch))
  lobe(cx, cy, scale * height * .26, scale * height * (.024 + .14 * elevation), .115)
  for (const { p, size } of feet) {
    const [x, y] = project(p)
    const radius = .5 * scale * Math.hypot(size.x * Math.cos(yaw), size.z * Math.sin(yaw))
    const depth = scale * (.003 * height + .5 * size.z * elevation)
    lobe(x, y, radius * 1.82, depth * 3, .22)
    lobe(x, y, radius * 1.2, depth * 1.48, .5)
  }
}

export function createStudio(canvas, ground) {
  const renderer = new WebGLRenderer({ canvas, antialias: true, alpha: true })
  renderer.outputColorSpace = SRGBColorSpace
  renderer.toneMapping = NoToneMapping
  renderer.setClearColor(0, 0)
  renderer.autoClear = false
  const ctx = ground.getContext('2d')
  const camera = new OrthographicCamera(-1, 1, 1, -1, .05, 16)
  camera.position.z = 6
  const scene = new Scene()
  const turn = new Group(), holder = new Group()
  turn.add(holder)
  scene.add(turn)

  // Low-contrast, non-shadow-casting fill preserves lighting captured in the
  // photographic albedo. The soft room reflection gives PBR glass and metal volume.
  const fill = new HemisphereLight(0xfffcfa, 0xe8edf5, 2.2)
  fill.position.set(-.35, .75, .65)
  scene.add(fill)
  if (renderer.extensions.has('EXT_color_buffer_float')) {
    const studio = new RoomEnvironment()
    const pmrem = new PMREMGenerator(renderer)
    scene.environment = pmrem.fromScene(studio, .055).texture
    scene.environmentIntensity = .36
    studio.dispose()
    pmrem.dispose()
  } else {
    fill.intensity = Math.PI
  }
  const paper = new MeshBasicMaterial({
    color: 0xe6efeb, side: DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
  })
  const lines = new MeshBasicMaterial({ color: 0x164b4a, wireframe: true, transparent: true, opacity: .46, depthWrite: false })
  let model, size, feet
  function clear() {
    disposeModel(model)
    model = null
    scene.overrideMaterial = null
    ctx.clearRect(0, 0, ground.width, ground.height)
    renderer.clear()
  }
  function setModel(group) {
    clear()
    model = group
    group.updateMatrixWorld(true)
    const box = new Box3().setFromObject(group, true)
    const center = box.getCenter(new Vector3())
    size = box.getSize(new Vector3())
    if (!Number.isFinite(size.y) || size.y <= 0) throw Error('Invalid model bounds')
    feet = group.userData.bust ? [] : contacts(group, center, size.y)
    holder.position.copy(center).negate()
    holder.add(group)
  }
  function resize(exporting = false) {
    const width = canvas.clientWidth, height = canvas.clientHeight
    if (!width || !height) return
    const longest = Math.max(width, height)
    const scale = exporting ? 2048 / longest : Math.min(2048 / longest, Math.max(1, devicePixelRatio))
    const w = Math.round(width * scale), h = Math.round(height * scale)
    if (canvas.width !== w || canvas.height !== h) renderer.setSize(w, h, false)
    if (!exporting && (ground.width !== w || ground.height !== h)) {
      ground.width = w
      ground.height = h
    }
  }
  function render(view, m, exporting = false) {
    resize(exporting)
    if (!model) return
    const yaw = MathUtils.degToRad(view.yaw), pitch = MathUtils.degToRad(view.pitch)
    turn.rotation.set(pitch, yaw, 0, 'XYZ')
    const metres = size.y / m.span
    const aspect = canvas.width / canvas.height
    camera.position.x = (view.x - m.center) * metres
    camera.position.y = (m.bottom - view.y) * metres - size.y / 2
    let half = view.height * metres / 2
    if (view.fit && view.part === 'body') {
      // Protect crown, soles and outstretched hands when a narrow panel or
      // rotated view makes the model larger than the photographic framing.
      const cos = Math.abs(Math.cos(yaw)), sin = Math.abs(Math.sin(yaw))
      const wide = size.x * cos + size.z * sin
      const tall = size.y * Math.cos(pitch) + (size.x * sin + size.z * cos) * Math.abs(Math.sin(pitch))
      half = Math.max(half, (wide * .512 + Math.abs(camera.position.x)) / aspect,
        tall * .512 + Math.abs(camera.position.y))
    }
    camera.top = half
    camera.bottom = -half
    camera.left = -half * aspect
    camera.right = half * aspect
    camera.updateProjectionMatrix()
    renderer.clear()
    if (view.wire) {
      scene.overrideMaterial = paper
      renderer.render(scene, camera)
      scene.overrideMaterial = lines
    }
    renderer.render(scene, camera)
    scene.overrideMaterial = null
    if (!exporting) groundShadow(ctx, feet, camera, turn, size.y, pitch, yaw)
  }
  return { setModel, render, clear }
}
