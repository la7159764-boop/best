<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import { ArrowRight, FileText, Stop, VolumeHigh } from 'reicon-vue'
import type { RoleSnapshot } from '../domain/interview'
import { avatarImage, portraitKey } from '../services/avatars'
import { getActionBadge, getRoleTheme, type RoleThemeProfile } from '../services/roleTheme'
import {
  finishCinematicFlyIn,
  stageState,
  type CharacterAction,
  type CharacterEmotion,
  type StageCameraMode,
  type StageSpeechBubble,
} from '../services/stageState'
import { replyMood } from '../services/replyMood'
import { isDarkTheme } from '../services/theme'
import { toggleSpeak, ttsState } from '../services/tts'
import AppIcon from './AppIcon.vue'
import SpeechBlocks from './SpeechBlocks.vue'
import { roomView, tableShot } from './seminar/camera'
import { seatPosition, shortestYaw, Turntable } from './seminar/turntable'
import { surface } from './seminar/surface'
import { createCampusSkins } from './seminar/campusSkins'
import { perform, type Performer } from './seminar/motion'
import { createArticulation, poseFace } from './seminar/articulation'
import { seatingDuration, leavingDuration } from './seminar/seating'
import { notebookDetails, laptopDetails, addTableTrim, waterDetails } from './seminar/desk'
import { createSeminarRoom } from './seminar/room'
import '../styles/interview-stage.css'

const props = withDefaults(defineProps<{
  roles: RoleSnapshot[]
  portraitPreview?: boolean
  previewMaster?: 'mobile' | 'desktop'
  sceneKey?: string
  turnId?: string
  cameraMode?: StageCameraMode
  activeRoleId?: string
  thinkingRoleId?: string
  linkFromRoleId?: string
  linkToRoleId?: string
  roleActions?: Record<string, CharacterAction>
  roleEmotions?: Record<string, CharacterEmotion>
  flyInToken?: number
  speechBubble?: StageSpeechBubble | null
  labelsVisible?: boolean
}>(), {
  sceneKey: 'setup',
  cameraMode: 'overview',
  roleActions: () => ({}),
  roleEmotions: () => ({}),
  flyInToken: 0,
  speechBubble: null,
  labelsVisible: true,
})

const emit = defineEmits<{
  select: [role: RoleSnapshot]
  bubbleClick: [bubble: StageSpeechBubble]
  bubbleEvidenceClick: [bubble: StageSpeechBubble, event: MouseEvent]
}>()

const host = ref<HTMLElement>()
const webglFallback = ref(false)
const introSettled = ref(false)
const flyInActive = ref(false)
const bubbleEl = ref<HTMLElement>()
const bubbleConnectorEl = ref<SVGLineElement>()
const thinkingEl = ref<HTMLElement>()
const labelElements = new Map<string, HTMLElement>()
const lineElements = new Map<string, SVGLineElement>()

function canCreateWebGLContext(): boolean {
  if (typeof document === 'undefined') return false
  try {
    const probe = document.createElement('canvas')
    const gl = probe.getContext('webgl2', { failIfMajorPerformanceCaveat: false })
    if (!gl) return false
    const lose = gl.getExtension('WEBGL_lose_context')
    lose?.loseContext()
    return true
  } catch {
    return false
  }
}

interface FallbackSeatLayout {
  role: RoleSnapshot
  theme: RoleThemeProfile
  shortName: string
  stance: string
  xPct: number
  yPct: number
  svgX: number
  svgY: number
}

const fallbackSeats = computed<FallbackSeatLayout[]>(() => {
  const list = props.roles
  const total = list.length
  if (!total) return []
  const cx = 250
  const cy = 206
  const rx = 148
  const ry = 112

  const makeSeat = (role: RoleSnapshot, svgX: number, svgY: number): FallbackSeatLayout => ({
    role,
    theme: themeForRole(role),
    shortName: shortRoleName(role.name),
    stance: shortStanceLabel(role),
    xPct: Number(((svgX / 500) * 100).toFixed(2)),
    yPct: Number(((svgY / 400) * 100).toFixed(2)),
    svgX,
    svgY,
  })

  if (total === 1) {
    return [makeSeat(list[0], cx, 108)]
  }

  const students = list.filter((r) => r.type === 'student')
  const teachers = list.filter((r) => r.type !== 'student')
  const seats: FallbackSeatLayout[] = []

  // Seat mentors across the upper-to-side arc facing the student with generous collision-free spacing
  const tCount = teachers.length
  const teacherAnglesDeg: Record<number, number[]> = {
    1: [-90],
    2: [-132, -48],
    3: [-164, -90, -16],
    4: [-174, -125, -55, -6],
    5: [-176, -138, -90, -42, -4],
  }
  const presetDeg = teacherAnglesDeg[tCount]
  teachers.forEach((role, idx) => {
    const deg = presetDeg
      ? presetDeg[idx]
      : (-176 + (tCount <= 1 ? 86 : (idx / (tCount - 1)) * 172))
    const rad = (deg * Math.PI) / 180
    const svgX = Math.round(cx + Math.cos(rad) * rx)
    const svgY = Math.round(cy + Math.sin(rad) * ry)
    seats.push(makeSeat(role, svgX, svgY))
  })

  // Seat student at the near edge of the seminar table (POV position facing the mentors)
  students.forEach((role, idx) => {
    const offset = students.length > 1 ? (idx - (students.length - 1) / 2) * 140 : 0
    seats.push(makeSeat(role, Math.round(cx + offset), 326))
  })

  return seats
})

const fallbackActiveSeat = computed(() => {
  const activeId = ttsState.speakingRoleId ?? props.activeRoleId ?? props.thinkingRoleId
  if (!activeId) return null
  return fallbackSeats.value.find((s) => s.role.id === activeId) ?? null
})

const fallbackDialogueArc = computed(() => {
  if (!props.linkFromRoleId || !props.linkToRoleId || props.linkFromRoleId === props.linkToRoleId) return null
  if (props.cameraMode === 'student-third-person' || props.cameraMode === 'setup-invite') return null
  const from = fallbackSeats.value.find((s) => s.role.id === props.linkFromRoleId)
  const to = fallbackSeats.value.find((s) => s.role.id === props.linkToRoleId)
  if (!from || !to) return null
  const sx = Math.round(250 + (from.svgX - 250) * 0.58)
  const sy = Math.round(206 + (from.svgY - 206) * 0.58)
  const ex = Math.round(250 + (to.svgX - 250) * 0.58)
  const ey = Math.round(206 + (to.svgY - 206) * 0.58)
  const mx = Math.round((sx + ex) * 0.5)
  const my = Math.round(Math.min(sy, ey) - 24)
  return {
    path: `M ${sx} ${sy} Q ${mx} ${my} ${ex} ${ey}`,
    color: to.theme.accent,
  }
})

interface CharacterRig extends Performer {
  portrait: string
  worldSeat: { seatPos: THREE.Vector3 }
  fromSeat?: { yaw: number, time: number }
  group: THREE.Group
  seatPos: THREE.Vector3
  baseRotY: number
  object: THREE.Group
  face: THREE.Group
  expression: THREE.Vector4
  chair: THREE.Mesh
  contact: THREE.Mesh
  soles: THREE.Vector3[]
  footShadows: THREE.Mesh<THREE.PlaneGeometry,THREE.MeshBasicMaterial>[]
  pose: ReturnType<ReturnType<typeof createCampusSkins>['createSeat']>['pose']
  progress: number
  accentHex: string
  accentColor: THREE.Color
  floorRingMat: THREE.MeshBasicMaterial
  nameplateStripMat: THREE.MeshStandardMaterial
  enteredAt: number
}

const people = new Map<string, CharacterRig>()
const worldSeats: CharacterRig['worldSeat'][] = []
const departing = new Map<CharacterRig, {time: number, progress: number}>()

interface CameraPreset {
  azimuth: number
  radius: number
  y: number
  targetX: number
  targetY: number
  targetZ: number
  fov: number
}

interface CameraTween {
  startTime: number
  duration: number
  fromAzimuth: number
  toAzimuth: number
  fromRadius: number
  toRadius: number
  fromY: number
  toY: number
  arcLift: number
  fromTargetX: number
  toTargetX: number
  fromTargetY: number
  toTargetY: number
  fromTargetZ: number
  toTargetZ: number
  fromFov: number
  toFov: number
  isIntro: boolean
  isCinematicDive?: boolean
  shuttleCurve?: THREE.CatmullRomCurve3
}

let scene: THREE.Scene
let camera: THREE.PerspectiveCamera
const renderCamera = new THREE.PerspectiveCamera()
let renderer: THREE.WebGLRenderer
let controls: OrbitControls
let peopleGroup: THREE.Group
let turntable: Turntable
const hemiLight = new THREE.HemisphereLight()
const windowSunLight = new THREE.DirectionalLight()
const faceLight = new THREE.DirectionalLight()
const bounce = new THREE.DirectionalLight()
const tableLight = new THREE.PointLight(0xffffff, 1, 5.5)
let lastShadowTime = -Infinity
let resizeObserver: ResizeObserver | undefined
let frameId = 0
let lastFrameTime = performance.now()
let cameraTween: CameraTween | null = null
let pointerStart = { x: 0, y: 0 }
let isUserDragging = false
let followAfterDrag = false

// 3D Shuttle Depth Motes & Inter-Character Dialogue Visuals
let softGlowTexture: THREE.CanvasTexture | null = null
let haloTexture: THREE.CanvasTexture | null = null
let shuttleMotes: THREE.Points | null = null
let shuttleMotePositions: Float32Array | null = null
let speakerHalo: THREE.Mesh | null = null
let speakerHaloMat: THREE.MeshBasicMaterial | null = null
let speakerHaloPos = new THREE.Vector3(0, 0.785, -0.42)
let speakerHaloOpacity = 0
const speakerHaloTargetColor = new THREE.Color('#0071e3')

let dialogueArcMesh: THREE.Mesh | null = null
let dialogueArcMat: THREE.MeshBasicMaterial | null = null
let dialogueArcBead: THREE.Sprite | null = null
let dialogueArcBeadMat: THREE.SpriteMaterial | null = null
let dialogueArcCurve: THREE.QuadraticBezierCurve3 | null = null
let dialogueArcStartTime = 0
let activeDialogueKey = ''

const shuttleSamplePos = new THREE.Vector3()
const arcBeadPos = new THREE.Vector3()

const raycaster = new THREE.Raycaster()
const pointer = new THREE.Vector2()
const anchor = new THREE.Vector3()
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')
const sky = new THREE.Color()

const castReady = ref(false)
let architecture: ReturnType<typeof createSeminarRoom>
let disposed = false
const lightweight = window.matchMedia('(max-width: 959px), (pointer: coarse)').matches
const campusSkins = createCampusSkins(lightweight, import.meta.env.DEV ? props.previewMaster : undefined)
const speech = createArticulation()
let lastSpokenTurn: string | undefined
// Mobile captions live outside the canvas. Take the text from the shared
// stage, including when a mentor is reading a previously selected turn.
watch([() => ttsState.utterance, () => ttsState.speakingKey, () => stageState.speechBubble?.turnId,
  () => props.sceneKey, () => stageState.visible, () => castReady.value], () => {
  const bubble = stageState.speechBubble
  const key = bubble ? props.sceneKey + '/' + bubble.turnId : undefined
  if (key && key !== lastSpokenTurn) lastSpokenTurn = undefined
  const voice = ttsState.utterance
  if (!stageState.visible || !castReady.value || reducedMotion.matches) {
    void speech.setSpeech()
    return
  }
  if (ttsState.speakingKey) lastSpokenTurn = key
  const source = voice ?? (bubble && key && key !== lastSpokenTurn ? {
    key, role:bubble.roleId, text:bubble.text, rate:1, started:performance.now(), spoken:false,
  } : undefined)
  void speech.setSpeech(source).catch(error => console.warn('未能读取口型字典',error))
})
watch(() => ttsState.boundary, mark => {
  if (mark) speech.boundary(mark.index,mark.time)
})
const speaker = computed(() => {
  if (props.cameraMode === 'role-inspect') return props.activeRoleId
  if (props.cameraMode !== 'meeting-focus' && props.cameraMode !== 'overview') return undefined
  return [ttsState.speakingRoleId, props.activeRoleId, props.linkToRoleId, props.thinkingRoleId]
    .find(id => id && props.roles.some(role => role.id === id))
})

function followSpeaker(instant = false) {
  if (!turntable || !controls || !castReady.value) return
  if (isUserDragging) {
    followAfterDrag = true
    return
  }
  const id = speaker.value
  const seat = id ? people.get(id)?.seatPos : undefined
  // A manual orbit is respected until the next speaker takes the floor.
  const yaw = cameraTween?.toAzimuth ?? currentAzimuth()
  turntable.align(seat, yaw, performance.now(), instant || reducedMotion.matches)
}

function shortRoleName(name: string) {
  return name.split('·')[0]?.trim() || name
}

function themeForRole(role: RoleSnapshot): RoleThemeProfile {
  return getRoleTheme(role.id, role.name, role.expertise)
}

function shortStanceLabel(role: RoleSnapshot): string {
  const theme = themeForRole(role)
  return theme.stanceTag.replace(/派$/, '')
}

function roleLabelStyle(role: RoleSnapshot) {
  const theme = themeForRole(role)
  return {
    '--role-accent': theme.accent,
    '--role-soft': isDarkTheme.value ? theme.darkSoftBg : theme.softBg,
    '--role-border': theme.border,
  }
}

const bubbleTheme = computed(() => {
  const b = props.speechBubble
  if (!b) return null
  return getRoleTheme(b.roleId, b.roleName, b.expertise)
})

const bubbleActionBadge = computed(() => {
  const b = props.speechBubble
  if (!b || !b.action) return null
  return getActionBadge(b.action, Boolean(b.isSupplement))
})

const isBubbleSpeaking = computed(() => {
  const b = props.speechBubble
  return Boolean(b && ttsState.speakingKey === `turn:${b.turnId}`)
})

function toggleBubbleTts() {
  const b = props.speechBubble
  if (!b) return
  toggleSpeak(`turn:${b.turnId}`, b.text, b.roleId, b.roleName, b.emotion)
}

function setLabelElement(id: string, element: unknown) {
  if (element instanceof HTMLElement) labelElements.set(id, element)
  else labelElements.delete(id)
}

function setLineElement(id: string, element: unknown) {
  if (element instanceof SVGLineElement) lineElements.set(id, element)
  else lineElements.delete(id)
}

function applySceneTheme(dark: boolean) {
  if (!scene || !renderer) return
  sky.set(dark ? '#172b53' : '#88bded')
  scene.environmentIntensity = dark ? .24 : .48
  renderer.toneMappingExposure = dark ? .93 : 1.01
  hemiLight.color.set(dark ? '#a2bbdf' : '#f0f7ff')
  hemiLight.groundColor.set(dark ? '#655b56' : '#d5c8b7')
  hemiLight.intensity = dark ? .6 : .81
  bounce.color.set(dark ? '#82a2da' : '#b4d5fc')
  bounce.intensity = dark ? .38 : .52
  windowSunLight.color.set(dark ? '#93bcff' : '#fff3de')
  windowSunLight.intensity = dark ? .94 : 2.16
  faceLight.color.set(dark ? '#ffdbb4' : '#ffeeda')
  faceLight.intensity = dark ? 1.13 : 1.20
  tableLight.color.set(dark ? '#ffdfb9' : '#fff3df')
  tableLight.intensity = dark ? 3.1 : .85
}

// Separate colour, relief and roughness maps keep the oak grain matte at grazing angles.
function createOakMaps() {
  const c = document.createElement('canvas')
  const res = lightweight ? 512 : 1024
  c.width = c.height = res
  const ctx = c.getContext('2d')!
  ctx.scale(res/1024,res/1024)
  const path = import.meta.env.BASE_URL + 'surfaces/'
  const ctxSize = 1024
  ctx.fillStyle='#b88e66'
  ctx.fillRect(0,0,ctxSize,ctxSize)
  const map = new THREE.CanvasTexture(c)
  map.colorSpace = THREE.SRGBColorSpace
  map.anisotropy = lightweight ? 2 : 6
  const { texture: detail, ready } = surface('oak-detail-'+res+'.webp', '#8093ff')
  detail.anisotropy = map.anisotropy
  function compass() {
    ctx.save()
    // A two-tone compass inlay is part of the oak texture. Its long point
    // stays aligned to the same spot on the desk throughout the rotation.
    ctx.translate(512, 512)
    ctx.beginPath()
    ctx.arc(0, 0, 152, 0, Math.PI * 2)
    ctx.fillStyle = '#334f56'
    ctx.fill()
    ctx.lineWidth = 8
    ctx.strokeStyle = '#e1b878'
    ctx.stroke()
    for (let point = 0; point < 4; point++) {
      ctx.beginPath()
      ctx.moveTo(-30, 0)
      ctx.lineTo(0, point === 0 ? -134 : -88)
      ctx.lineTo(30, 0)
      ctx.fillStyle = point === 0 ? '#ffce81' : '#97b9b6'
      ctx.fill()
      ctx.rotate(Math.PI / 2)
    }
    ctx.restore()
  }
  compass()
  const colour = new THREE.ImageLoader().loadAsync(path+'oak-'+res+'.webp').then(image=>{
    if (disposed) return
    ctx.drawImage(image,0,0,ctxSize,ctxSize)
    compass()
    map.needsUpdate=true
  }).catch(error => console.warn('使用备用桌面颜色', error))
  return {map, detail, ready: Promise.all([ready, colour])}
}

function createRealisticTable(oak: ReturnType<typeof createOakMaps>): THREE.Group {
  const group = new THREE.Group()
  const topMat = new THREE.MeshPhysicalMaterial({
    map: oak.map,
    bumpMap: oak.detail,
    bumpScale: .00032,
    roughnessMap: oak.detail,
    roughness: .79,
    metalness: 0,
    clearcoat: .27,
    clearcoatRoughness: .19,
    envMapIntensity: 1.15,
  })
  architecture.reflectiveOak(topMat)
  const metalBaseMat = new THREE.MeshPhysicalMaterial({
    color: '#6b6863',
    roughness: 0.28,
    metalness: 0.42,
    clearcoat: 0.2,
    envMapIntensity: 1.3,
  })

  const top = new THREE.Mesh(new THREE.CylinderGeometry(0.74, 0.73, 0.038, 72), topMat)
  top.position.y = 0.764
  top.castShadow = true
  top.receiveShadow = true
  group.add(top)
  addTableTrim(group)

  // The off-centre brass cable port and the grain make the tabletop's rotation readable.
  const port = new THREE.Mesh(new THREE.CylinderGeometry(.049, .049, .006, 32),
    new THREE.MeshStandardMaterial({ color: '#be9051', metalness: .83, roughness: .32 }))
  port.name = 'Cable port'
  port.position.set(.204, .784, .198)
  const socket = new THREE.Mesh(new THREE.CylinderGeometry(.039, .039, .004, 32),
    new THREE.MeshStandardMaterial({ color: '#403531', roughness: .55 }))
  socket.position.y = .003
  port.add(socket)
  group.add(port)

  const column = new THREE.Mesh(new THREE.CylinderGeometry(0.13, 0.21, 0.71, 40), metalBaseMat)
  column.position.y = 0.37
  column.castShadow = true
  group.add(column)

  const ground = new THREE.Mesh(new THREE.PlaneGeometry(2.05,2.05).rotateX(-Math.PI/2),
    new THREE.MeshBasicMaterial({ map:createRadialGlowTexture('#ffffff','#ffffff82','#ffffff00'), transparent:true, color:'#10191c',opacity:.69,depthWrite:false }))
  ground.position.y=.0032
  group.add(ground)
  const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.40, 0.43, 0.045, 48), metalBaseMat)
  foot.position.y = 0.022
  foot.receiveShadow = true
  group.add(foot)

  return group
}

function createPersonAtSeat(role: RoleSnapshot, index: number, total: number): CharacterRig {
  const { seatPos, baseRotY } = seatPosition(index, total)
  const theme = themeForRole(role)
  const accentColor = new THREE.Color(theme.accent)

  const group = new THREE.Group()
  group.position.copy(seatPos)
  group.rotation.y = baseRotY
  group.userData = { roleId: role.id }

  const body = campusSkins.createSeat(role)
  const { chair } = body
  group.add(chair, body.object)

  // Broad contact shade under the seat and shoes, including in night lighting.
  const contact = new THREE.Mesh(
    new THREE.PlaneGeometry(.99, 1.27),
    new THREE.MeshBasicMaterial({
      map: softGlowTexture, color: '#241c23', transparent: true, opacity: .36, depthWrite: false,
    }),
  )
  contact.rotation.x = -Math.PI / 2
  contact.position.set(0, .003, .09)
  group.add(contact)
  const footShadows = body.soles.map(() => {
    const mark = new THREE.Mesh(new THREE.PlaneGeometry(.187,.362),
      new THREE.MeshBasicMaterial({map:softGlowTexture,color:'#0b1520',depthWrite:false,transparent:true}))
    mark.rotation.order = 'YXZ'
    mark.rotation.x = -Math.PI/2
    group.add(mark)
    return mark
  })

  // Subtle role-colored floor ring under chair (pulses bright when speaking)
  const floorRingMat = new THREE.MeshBasicMaterial({
    color: accentColor,
    transparent: true,
    opacity: 0.24,
    depthWrite: false,
  })
  const floorRing = new THREE.Mesh(new THREE.RingGeometry(0.32, 0.365, 44), floorRingMat)
  floorRing.rotation.x = -Math.PI / 2
  floorRing.position.set(0, 0.006, chair.position.z)
  group.add(floorRing)

  // --- Photorealistic Tabletop Props with Persona Color Details & Animated Writing Pen ---
  let pen: THREE.Mesh | undefined
  let heldPen: THREE.Mesh | undefined
  if (role.type === 'teacher' && index % 2 === 0 && props.sceneKey !== 'replay:mood') {
    const laptopBase = new THREE.Mesh(
      new RoundedBoxGeometry(0.32, 0.01, 0.22, 2, 0.003),
      new THREE.MeshStandardMaterial({ color: '#c8cdd4', metalness: 0.91, roughness: 0.38 }),
    )
    laptopBase.position.set(-0.04, 0.788, 0.47)
    laptopBase.castShadow = true
    group.add(laptopBase)

    const laptopLid = new THREE.Mesh(
      new RoundedBoxGeometry(0.32, 0.21, 0.008, 2, 0.003),
      new THREE.MeshStandardMaterial({ color: '#bfc5cd', metalness: 0.90, roughness: 0.34 }),
    )
    laptopLid.position.set(-0.04, 0.892, 0.58)
    laptopLid.rotation.x = -0.22
    laptopLid.castShadow = true
    group.add(laptopLid)
    laptopDetails(laptopBase,laptopLid)

    const laptopBadge = new THREE.Mesh(
      new RoundedBoxGeometry(0.09, 0.014, 0.004, 2, 0.002),
      new THREE.MeshStandardMaterial({ color: accentColor, roughness: .45 }),
    )
    laptopBadge.position.set(-0.04, 0.91, 0.586)
    laptopBadge.rotation.x = -0.22
    group.add(laptopBadge)
  } else {
    const coverColor = new THREE.Color('#f3f1ec').lerp(accentColor, 0.28)
    const notebook = new THREE.Mesh(
      new RoundedBoxGeometry(0.28, 0.016, 0.2, 2, 0.004),
      new THREE.MeshStandardMaterial({ color: coverColor, roughness: 0.72 }),
    )
    notebook.position.set(-0.04, 0.791, 0.46)
    notebook.rotation.y = 0.06
    notebook.receiveShadow = true
    group.add(notebook)
    notebookDetails(notebook,accentColor)

    pen = new THREE.Mesh(
      new THREE.CylinderGeometry(0.006, 0.006, 0.16, 8),
      new THREE.MeshStandardMaterial({ color: accentColor, metalness: 0.45, roughness: 0.28 }),
    )
    pen.rotation.z = Math.PI / 2
    pen.rotation.y = 0.32
    pen.position.set(0.015, 0.805, 0.46)
    group.add(pen)
    heldPen = pen.clone()
    heldPen.rotation.set(0.36, 0, -0.42)
    heldPen.position.set(.005, .01, 0)
    heldPen.visible = false
    body.grip.add(heldPen)
  }

  // Tabletop Acrylic Identity Nameplate with Luminous Persona Color Bar
  const nameplateBody = new THREE.Mesh(
    new RoundedBoxGeometry(0.145, 0.042, 0.014, 2, 0.003),
    new THREE.MeshStandardMaterial({ color: '#242b35', roughness: 0.35, metalness: 0.5 }),
  )
  nameplateBody.position.set(0.145, 0.803, 0.56)
  nameplateBody.rotation.x = -0.24
  nameplateBody.rotation.y = -0.18
  nameplateBody.castShadow = true
  group.add(nameplateBody)

  const nameplateStripMat = new THREE.MeshStandardMaterial({
    color: accentColor,
    emissive: accentColor,
    emissiveIntensity: 0.35,
    roughness: 0.22,
    metalness: 0.15,
  })
  const nameplateStrip = new THREE.Mesh(
    new RoundedBoxGeometry(0.136, 0.011, 0.017, 2, 0.002),
    nameplateStripMat,
  )
  nameplateStrip.position.set(0.145, 0.818, 0.561)
  nameplateStrip.rotation.x = -0.24
  nameplateStrip.rotation.y = -0.18
  group.add(nameplateStrip)

  // Physical refractive water glass
  const glassCup = new THREE.Mesh(
    new THREE.CylinderGeometry(0.036, 0.031, 0.092, 48, 1, true),
    lightweight ? new THREE.MeshStandardMaterial({
      color: '#d7e9ed', transparent: true, opacity: .23, roughness: .11, envMapIntensity: 1.45, depthWrite:false,
    }) : new THREE.MeshPhysicalMaterial({
      color: '#f4f9ff',
      roughness: 0.06,
      metalness: 0.0,
      transmission: 0.88,
      ior: 1.51,
      thickness: 0.04,
      envMapIntensity: 1.4,
    }),
  )
  glassCup.position.set(0.24, 0.833, 0.47)
  glassCup.material.onBeforeCompile = shader=>{
    shader.fragmentShader=shader.fragmentShader.replace('#include <opaque_fragment>',`
      float grazing = pow(1.-clamp(dot(normal,normalize(vViewPosition)),0.,1.),5.);
      outgoingLight += vec3(.30,.36,.40)*grazing;
      diffuseColor.a = mix(diffuseColor.a,.90,grazing);
      #include <opaque_fragment>`)
  }
  group.add(glassCup)
  waterDetails(glassCup)

  return {
    portrait: portraitKey(role),
    worldSeat: { seatPos: seatPos.clone() },
    group,
    seatPos,
    baseRotY,
    ...body,
    contact, footShadows,
    progress: 0,
    accentHex: theme.accent,
    accentColor,
    floorRingMat,
    nameplateStripMat,
    cue: '',
    since: 0,
    phase: index * 1.45,
    enteredAt: performance.now(),
    lookYaw: 0,
    pen,
    heldPen,
  }
}

function disposeObject(root: THREE.Object3D) {
  root.traverse((obj) => {
    if (obj instanceof THREE.SkinnedMesh) obj.skeleton.dispose()
    if (obj instanceof THREE.Mesh) {
      if (obj.userData.castInstance) {
        obj.material.dispose()
        return
      }
      obj.geometry.dispose()
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material]
      for (const material of mats) {
        if (material instanceof THREE.MeshBasicMaterial && material.map && material.map !== softGlowTexture) material.map.dispose()
        if (material instanceof THREE.MeshStandardMaterial) {
          for (const texture of new Set([material.map, material.bumpMap, material.roughnessMap])) {
            if (texture && texture !== softGlowTexture && texture !== haloTexture) texture.dispose()
          }
        }
        material.dispose()
      }
    }
  })
}

function createRadialGlowTexture(inner: string, mid: string, outer: string) {
  const canvas = document.createElement('canvas')
  canvas.width = 128
  canvas.height = 128
  const ctx = canvas.getContext('2d')!
  const grad = ctx.createRadialGradient(64, 64, 2, 64, 64, 62)
  grad.addColorStop(0, inner)
  grad.addColorStop(0.45, mid)
  grad.addColorStop(1, outer)
  ctx.fillStyle = grad
  ctx.fillRect(0, 0, 128, 128)
  const tex = new THREE.CanvasTexture(canvas)
  tex.colorSpace = THREE.SRGBColorSpace
  return tex
}

function initSceneEffects() {
  softGlowTexture = createRadialGlowTexture(
    'rgba(255, 255, 255, 0.96)',
    'rgba(255, 255, 255, 0.56)',
    'rgba(255, 255, 255, 0)',
  )
  // Neutral white radial texture so MeshBasicMaterial.color tints cleanly to each mentor's accent
  haloTexture = createRadialGlowTexture(
    'rgba(255, 255, 255, 0.72)',
    'rgba(255, 255, 255, 0.34)',
    'rgba(255, 255, 255, 0)',
  )

  const moteCount = 48
  shuttleMotePositions = new Float32Array(moteCount * 3)
  for (let i = 0; i < moteCount; i++) {
    shuttleMotePositions[i * 3] = (Math.random() - 0.5) * 6.4
    shuttleMotePositions[i * 3 + 1] = 0.65 + Math.random() * 1.95
    shuttleMotePositions[i * 3 + 2] = 0.6 + Math.random() * 8.2
  }
  const moteGeo = new THREE.BufferGeometry()
  moteGeo.setAttribute('position', new THREE.BufferAttribute(shuttleMotePositions, 3))
  const moteMat = new THREE.PointsMaterial({
    map: softGlowTexture,
    color: '#7ec8ff',
    size: 0.14,
    transparent: true,
    opacity: 0,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    sizeAttenuation: true,
  })
  shuttleMotes = new THREE.Points(moteGeo, moteMat)
  shuttleMotes.visible = false
  scene.add(shuttleMotes)

  speakerHaloMat = new THREE.MeshBasicMaterial({
    map: haloTexture,
    color: '#0071e3',
    transparent: true,
    opacity: 0,
    depthWrite: false,
  })
  speakerHalo = new THREE.Mesh(new THREE.CircleGeometry(0.34, 40), speakerHaloMat)
  speakerHalo.rotation.x = -Math.PI / 2
  speakerHalo.position.copy(speakerHaloPos)
  speakerHalo.visible = false
  turntable.add(speakerHalo)

  dialogueArcBeadMat = new THREE.SpriteMaterial({
    map: softGlowTexture,
    color: '#6ec0ff',
    transparent: true,
    opacity: 0,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  })
  dialogueArcBead = new THREE.Sprite(dialogueArcBeadMat)
  dialogueArcBead.scale.set(0.15, 0.15, 1)
  dialogueArcBead.visible = false
  turntable.add(dialogueArcBead)
}

function clearDialogueArc() {
  if (dialogueArcMesh) {
    turntable.remove(dialogueArcMesh)
    dialogueArcMesh.geometry.dispose()
    dialogueArcMesh = null
  }
  if (dialogueArcMat) {
    dialogueArcMat.dispose()
    dialogueArcMat = null
  }
  if (dialogueArcBead) {
    dialogueArcBead.visible = false
  }
  dialogueArcCurve = null
  activeDialogueKey = ''
}

function syncDialogueArc() {
  if (!scene) return
  const fromId = props.linkFromRoleId
  const toId = props.linkToRoleId
  if (!fromId || !toId || fromId === toId || props.cameraMode === 'student-third-person' || props.cameraMode === 'setup-invite') {
    clearDialogueArc()
    return
  }
  const fromRig = people.get(fromId)
  const toRig = people.get(toId)
  if (!fromRig || !toRig) {
    clearDialogueArc()
    return
  }
  const key = `${fromId}->${toId}:${props.turnId ?? props.speechBubble?.turnId ?? ''}`
  if (key === activeDialogueKey && dialogueArcMesh) return

  clearDialogueArc()
  activeDialogueKey = key

  const start = new THREE.Vector3(fromRig.seatPos.x * 0.64, 0.90, fromRig.seatPos.z * 0.64)
  const end = new THREE.Vector3(toRig.seatPos.x * 0.64, 0.90, toRig.seatPos.z * 0.64)
  const mid = start.clone().add(end).multiplyScalar(0.36)
  mid.y = 1.18

  dialogueArcCurve = new THREE.QuadraticBezierCurve3(start, mid, end)
  const tubeGeo = new THREE.TubeGeometry(dialogueArcCurve, 32, 0.0052, 6, false)
  dialogueArcMat = new THREE.MeshBasicMaterial({
    color: toRig.accentColor,
    transparent: true,
    opacity: reducedMotion.matches ? 0.25 : 0.48,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  })
  dialogueArcMesh = new THREE.Mesh(tubeGeo, dialogueArcMat)
  turntable.add(dialogueArcMesh)
  dialogueArcStartTime = performance.now()
  if (dialogueArcBead && dialogueArcBeadMat && !reducedMotion.matches) {
    dialogueArcBeadMat.color.copy(toRig.accentColor)
    dialogueArcBead.visible = true
    dialogueArcBead.position.copy(start)
  }
}

function placeAtSeat(rig: CharacterRig, progress: number, leaving = false) {
  rig.progress = progress
  rig.group.visible = progress > 0
  if (!rig.group.visible) return
  const path = rig.pose(progress,leaving)
  rig.chair.position.z = path.chair
  rig.contact.position.z = path.chair + .1
  rig.footShadows.forEach((mark,i) => {
    const sole = rig.soles[i]
    mark.position.set(sole.x,.005,sole.z)
    mark.rotation.y=path.yaw
    mark.material.opacity = path.opacity * Math.max(.15,.68 - sole.y*11)
  })
  const material = rig.chair.material as THREE.MeshStandardMaterial
  const fade = path.furniture < 1
  if (material.transparent !== fade) {
    material.transparent = fade
    material.needsUpdate = true
  }
  material.opacity = path.furniture
  const shade = rig.contact.material as THREE.MeshBasicMaterial
  shade.opacity = .46 * path.furniture
  if (progress < .98) {
    if (rig.heldPen) rig.heldPen.visible = false
    if (rig.pen) rig.pen.visible = true
  }
}

function releaseSeat(rig: CharacterRig) {
  peopleGroup.remove(rig.group)
  disposeObject(rig.group)
  departing.delete(rig)
}

let renderedScene = ''
function rebuildPeople() {
  if (!peopleGroup || !castReady.value) return
  const now = performance.now()
  // Opening an existing interview restores a single snapshot. Waiting for
  // the outgoing group to walk away would leave an empty table in the replay.
  const restore = renderedScene !== props.sceneKey && /^(replay|live|local):/.test(props.sceneKey)
  renderedScene = props.sceneKey
  const immediate = restore || reducedMotion.matches || !stageState.visible || document.hidden
  if (immediate) {
    for (const rig of departing.keys()) releaseSeat(rig)
  }
  for (const [id, entry] of people) {
    if (props.roles.some(role => role.id === id && portraitKey(role) === entry.portrait)) continue
    people.delete(id)
    if (immediate || !entry.progress) releaseSeat(entry)
    else {
      departing.set(entry, { time: now, progress: entry.progress })
      entry.group.userData.roleId = undefined
    }
  }

  let delay = 0
  for (const exit of departing.values()) {
    delay = Math.max(delay, exit.time + leavingDuration * exit.progress - now)
  }
  let arrivals = 0
  props.roles.forEach((role, index) => {
    const seated = people.get(role.id)
    if (seated) {
      const { seatPos, baseRotY } = seatPosition(index, props.roles.length)
      if (immediate) {
        seated.fromSeat = undefined
        seated.group.rotation.y = baseRotY
        seated.group.position.copy(seatPos)
        seated.enteredAt = now-seatingDuration
        placeAtSeat(seated, 1)
      }
      if (!seatPos.equals(seated.seatPos)) {
        if (!immediate) seated.fromSeat = { yaw: seated.group.rotation.y, time: now + delay }
        seated.seatPos.copy(seatPos)
        seated.baseRotY = baseRotY
      }
      return
    }
    const rig = createPersonAtSeat(role, index, props.roles.length)
    rig.enteredAt = immediate ? now-seatingDuration : now + delay + 125*arrivals++
    placeAtSeat(rig, immediate ? 1 : 0)
    peopleGroup.add(rig.group)
    people.set(role.id, rig)
  })
  worldSeats.length = 0
  for (const rig of people.values()) worldSeats.push(rig.worldSeat)
  syncDialogueArc()
}

function currentAzimuth() {
  return Math.atan2(camera.position.x - controls.target.x, camera.position.z - controls.target.z)
}

function cameraPresetForMode(mode: StageCameraMode): CameraPreset {
  const aspect = Math.max(.32, camera.aspect)
  const fit = (halfWidth: number, fov: number) =>
    Math.max(3.25, halfWidth / (Math.tan(THREE.MathUtils.degToRad(fov / 2)) * aspect))

  if (mode === 'student-third-person') {
    if (import.meta.env.DEV && props.portraitPreview) {
      const rebuilt = !props.previewMaster
      return { azimuth: -.065, radius: 3.25, y: 1.29, targetX: 0, targetY: rebuilt ? 1.158 : 1.12,
        targetZ: -.95, fov: Math.max(rebuilt ? 9.8 : 9, 7/aspect) }
    }
    if (import.meta.env.DEV && props.sceneKey === 'replay:mood') {
      return { azimuth: -.095, radius: 3.25, y: 1.36, targetX: 0, targetY: 1, targetZ: -.87, fov: Math.max(16, 17/aspect) }
    }
    const fov = 28
    return { azimuth: -.18, radius: fit(.54, fov), y: 1.42, targetX: 0, targetY: .95, targetZ: -.82, fov }
  }

  // One fixed room view for the entire discussion. The tabletop takes
  // the new speaker to the far seat without slewing the room or camera.
  return tableShot(aspect)
}

function buildShuttleCurve(target: CameraPreset) {
  const endPos = new THREE.Vector3(
    target.targetX + Math.sin(target.azimuth) * target.radius,
    target.y,
    target.targetZ + Math.cos(target.azimuth) * target.radius,
  )
  const start = new THREE.Vector3(-1.72, 2.24, Math.min(10.3, Math.max(8.6, endPos.z + 2.2)))
  return new THREE.CatmullRomCurve3([
    start,
    start.clone().lerp(endPos, .41),
    new THREE.Vector3(THREE.MathUtils.lerp(.31, endPos.x, .65), 1.65, THREE.MathUtils.lerp(start.z, endPos.z, .76)),
    endPos,
  ], false, 'catmullrom', 0.45)
}

function retargetFlyIn(tween: CameraTween) {
  const target = cameraPresetForMode(props.cameraMode)
  tween.toAzimuth = target.azimuth
  tween.toRadius = target.radius
  tween.toY = target.y
  tween.toTargetX = target.targetX
  tween.toTargetY = target.targetY
  tween.toTargetZ = target.targetZ
  tween.toFov = target.fov
  tween.shuttleCurve = buildShuttleCurve(target)
}

function startCameraTransition(duration = 1050, isIntro = false) {
  if (!camera || !controls) return
  const target = cameraPresetForMode(props.cameraMode)
  if (reducedMotion.matches) {
    cameraTween = null
    controls.enabled = true
    camera.position.set(
      target.targetX + Math.sin(target.azimuth) * target.radius,
      target.y,
      target.targetZ + Math.cos(target.azimuth) * target.radius,
    )
    controls.target.set(target.targetX, target.targetY, target.targetZ)
    camera.fov = target.fov
    camera.updateProjectionMatrix()
    controls.update()
    introSettled.value = true
    finishCinematicFlyIn()
    return
  }

  const fromAz = currentAzimuth()
  const fromRad = Math.hypot(camera.position.x - controls.target.x, camera.position.z - controls.target.z)
  let deltaAz = target.azimuth - fromAz
  while (deltaAz > Math.PI) deltaAz -= Math.PI * 2
  while (deltaAz < -Math.PI) deltaAz += Math.PI * 2

  cameraTween = {
    startTime: performance.now(),
    duration,
    fromAzimuth: fromAz,
    toAzimuth: fromAz + deltaAz,
    fromRadius: fromRad,
    toRadius: target.radius,
    fromY: camera.position.y,
    toY: target.y,
    arcLift: isIntro ? 0.32 : 0.08,
    fromTargetX: controls.target.x,
    toTargetX: target.targetX,
    fromTargetY: controls.target.y,
    toTargetY: target.targetY,
    fromTargetZ: controls.target.z,
    toTargetZ: target.targetZ,
    fromFov: camera.fov,
    toFov: target.fov,
    isIntro,
  }
  controls.enabled = !isIntro
}

function startCinematicFlyIn() {
  if (webglFallback.value || !camera || !controls) {
    introSettled.value = true
    flyInActive.value = false
    finishCinematicFlyIn()
    return
  }
  const target = cameraPresetForMode(props.cameraMode)
  if (reducedMotion.matches) {
    startCameraTransition(240, false)
    finishCinematicFlyIn()
    return
  }
  introSettled.value = false
  flyInActive.value = true
  const shuttleCurve = buildShuttleCurve(target)
  const startPos = shuttleCurve.getPoint(0)
  camera.position.copy(startPos)
  controls.target.set(0.32, 1.24, -0.85)
  camera.fov = 68
  camera.updateProjectionMatrix()
  camera.lookAt(controls.target)

  if (shuttleMotes) {
    shuttleMotes.visible = true
  }

  cameraTween = {
    startTime: performance.now(),
    duration: 2250,
    fromAzimuth: Math.atan2(startPos.x, startPos.z),
    toAzimuth: target.azimuth,
    fromRadius: Math.hypot(startPos.x, startPos.z),
    toRadius: target.radius,
    fromY: startPos.y,
    toY: target.y,
    arcLift: 0,
    fromTargetX: 0.32,
    toTargetX: target.targetX,
    fromTargetY: 1.24,
    toTargetY: target.targetY,
    fromTargetZ: -0.85,
    toTargetZ: target.targetZ,
    fromFov: 68,
    toFov: target.fov,
    isIntro: true,
    isCinematicDive: true,
    shuttleCurve,
  }
  controls.enabled = false
}

function updateLabels() {
  if (!host.value || !camera || !props.labelsVisible) return
  const width = host.value.clientWidth
  const height = host.value.clientHeight
  if (!width || !height) return

  interface PlacedLabel {
    roleId: string
    headX: number
    headY: number
    templeX: number
    templeY: number
    x: number
    y: number
    halfW: number
    hidden: boolean
  }

  const placed: PlacedLabel[] = []
  const compact = width < 600 || height < 420
  const minY = compact ? 32 : 60
  for (const role of props.roles) {
    const rig = people.get(role.id)
    if (!rig) continue
    // World space includes the common parent rotation and the entry/exit motion.
    rig.face.getWorldPosition(anchor)
    const foreground = anchor.x * renderCamera.position.x + anchor.z * renderCamera.position.z > .6
    anchor.project(renderCamera)
    const headX = Math.round((anchor.x * 0.5 + 0.5) * width)
    const headY = Math.round((-anchor.y * 0.5 + 0.5) * height)
    const hidden = !rig.group.visible || rig.progress < .23 || Math.abs(anchor.z) > 1 || Math.abs(anchor.x) > 1 || Math.abs(anchor.y) > 1

    rig.face.getWorldPosition(anchor)
    anchor.y -= .14
    anchor.project(renderCamera)
    const templeX = Math.round((anchor.x * 0.5 + 0.5) * width)
    const templeY = Math.round((-anchor.y * 0.5 + 0.5) * height)

    const el = labelElements.get(role.id)
    const halfW = (el?.offsetWidth || 124) * 0.5
    const y = Math.round(THREE.MathUtils.clamp(foreground
      ? templeY + (compact ? 61 : 113) : headY - (compact ? 6 : 16), minY, height - 10))
    const x = Math.round(Math.max(halfW + 10, Math.min(width - halfW - 10, headX)))
    placed.push({ roleId: role.id, headX, headY, templeX, templeY, x, y, halfW, hidden })
  }

  // Reserve the speaker's position before placing nearby labels.
  // Move colliding labels up, never down over somebody's face.
  placed.sort((a, b) => Number(b.roleId === speaker.value) - Number(a.roleId === speaker.value) || b.y - a.y)
  const spacing = compact ? 29 : 44
  for (let i = 1; i < placed.length; i++) {
    const curr = placed[i]
    if (curr.hidden) continue
    const prior = placed.slice(0, i).filter(prev => !prev.hidden && Math.abs(curr.x - prev.x) < prev.halfW + curr.halfW + 4)
    for (const prev of prior.sort((a, b) => b.y - a.y)) {
      if (Math.abs(curr.y - prev.y) < spacing) curr.y = prev.y - spacing
    }
    if (curr.y < minY) {
      const leftSide = curr.headX < width / 2
      curr.x = leftSide ? curr.halfW + 6 : width - curr.halfW - 6
      curr.y = minY
      curr.hidden = placed.slice(0, i).some(other => !other.hidden &&
        Math.abs(curr.x - other.x) < other.halfW + curr.halfW && Math.abs(curr.y - other.y) < spacing)
    }
  }

  for (const item of placed) {
    const label = labelElements.get(item.roleId)
    const line = lineElements.get(item.roleId)
    if (!label || !line) continue
    label.style.left = `${item.x}px`
    label.style.top = `${item.y}px`
    label.style.visibility = item.hidden ? 'hidden' : 'visible'
    line.setAttribute('x1', `${item.headX}`)
    line.setAttribute('y1', `${item.headY}`)
    line.setAttribute('x2', `${item.x}`)
    line.setAttribute('y2', `${item.y + 2}`)
    line.style.visibility = item.hidden ? 'hidden' : 'visible'
  }

  if (bubbleEl.value && props.speechBubble) {
    const speaker = placed.find((p) => p.roleId === props.speechBubble?.roleId)
    if (speaker && !speaker.hidden && props.labelsVisible) {
      const mobile = window.innerWidth < 960
      const maxW = mobile ? 372 : 358
      const bubbleWidth = Math.min(maxW, width - 24)
      const clampedLeft = Math.round(Math.min(width - bubbleWidth - 12, Math.max(12, speaker.x - bubbleWidth * 0.5)))
      const bubbleCenter = clampedLeft + bubbleWidth * 0.5
      const overlappingPills = placed.filter(
        (person) => !person.hidden && (
          person.roleId === speaker.roleId ||
          Math.abs(person.x - bubbleCenter) < bubbleWidth * 0.5 + person.halfW - 4
        ),
      )
      const highestPillTop = overlappingPills.length
        ? Math.min(...overlappingPills.map((person) => person.y - 38))
        : speaker.y - 38
      const minTop = mobile ? 120 : 62
      // Keep the live speaker's forehead clear on short laptop viewports.
      bubbleEl.value.classList.toggle('is-tight', speaker.headY - minTop < 119)
      const bubbleHeight = bubbleEl.value.offsetHeight || 78
      const clampedTop = Math.round(Math.max(minTop, highestPillTop - bubbleHeight - 12))
      const tailX = Math.round(Math.max(24, Math.min(bubbleWidth - 24, speaker.x - clampedLeft)))

      bubbleEl.value.style.width = `${bubbleWidth}px`
      bubbleEl.value.style.left = `${clampedLeft}px`
      bubbleEl.value.style.top = `${clampedTop}px`
      bubbleEl.value.style.setProperty('--tail-x', `${tailX}px`)
      bubbleEl.value.style.visibility = 'visible'
      for (const item of overlappingPills) {
        if (item.y - 38 >= clampedTop + bubbleHeight) continue
        const pill = labelElements.get(item.roleId)
        const line = lineElements.get(item.roleId)
        if (pill) pill.style.visibility = 'hidden'
        if (line) line.style.visibility = 'hidden'
      }

      if (bubbleConnectorEl.value) {
        const tailTipY = clampedTop + bubbleHeight + 7
        const pillTopY = speaker.y - 36
        if (pillTopY - tailTipY > 6) {
          bubbleConnectorEl.value.setAttribute('x1', `${clampedLeft + tailX}`)
          bubbleConnectorEl.value.setAttribute('y1', `${tailTipY}`)
          bubbleConnectorEl.value.setAttribute('x2', `${speaker.x}`)
          bubbleConnectorEl.value.setAttribute('y2', `${pillTopY}`)
          bubbleConnectorEl.value.style.visibility = 'visible'
        } else {
          bubbleConnectorEl.value.style.visibility = 'hidden'
        }
      }
    } else {
      bubbleEl.value.style.visibility = 'hidden'
      if (bubbleConnectorEl.value) bubbleConnectorEl.value.style.visibility = 'hidden'
    }
  } else if (bubbleConnectorEl.value) {
    bubbleConnectorEl.value.style.visibility = 'hidden'
  }

  if (thinkingEl.value && props.thinkingRoleId) {
    const thinker = placed.find((p) => p.roleId === props.thinkingRoleId)
    if (thinker && !thinker.hidden && props.labelsVisible) {
      const preferLeft = thinker.x > width * 0.62
      const originX = preferLeft ? thinker.x - 10 : thinker.x + 10
      const clampedX = Math.round(Math.min(width - 48, Math.max(48, originX)))
      const clampedY = Math.round(Math.max(92, thinker.y - 38))
      thinkingEl.value.style.left = `${clampedX}px`
      thinkingEl.value.style.top = `${clampedY}px`
      thinkingEl.value.dataset.side = preferLeft ? 'left' : 'right'
      thinkingEl.value.style.visibility = 'visible'
    } else {
      thinkingEl.value.style.visibility = 'hidden'
    }
  }
}

function resolveAction(roleId: string, rig: CharacterRig, now: number): CharacterAction {
  if (ttsState.speakingRoleId) return ttsState.speakingRoleId === roleId ? 'speaking' : 'listening'
  const explicit = props.roleActions[roleId]
  if (explicit) return explicit
  if (props.thinkingRoleId === roleId) return 'thinking'
  if (props.activeRoleId === roleId) return 'speaking'
  if (props.linkToRoleId === roleId && props.activeRoleId && props.activeRoleId !== roleId) return 'nodding'
  if (now - rig.enteredAt < seatingDuration + 850) return 'greeting'
  return 'idle'
}

function animate(time: number) {
  frameId = requestAnimationFrame(animate)
  if (!host.value?.offsetWidth || document.hidden) return

  if (lightweight) {
    const moving = turntable.moving || isUserDragging || cameraTween || departing.size ||
      [...people.values()].some(rig => rig.progress < 1 || rig.fromSeat)
    if (time - lastFrameTime < (moving ? 15 : 32)) return
  }
  turntable.advance(time, reducedMotion.matches)
  const tSec = time * 0.001
  const delta = Math.min(0.05, Math.max(0.001, (time - lastFrameTime) * 0.001))
  lastFrameTime = time

  if (cameraTween) {
    const raw = Math.max(0, Math.min(1, (time - cameraTween.startTime) / cameraTween.duration))
    const rawEased = cameraTween.isCinematicDive
      ? (raw < 0.35
          ? 0.5 * Math.pow(raw / 0.35, 1.75) * 0.72
          : 0.36 + 0.64 * (1 - Math.pow(1 - (raw - 0.35) / 0.65, 3.2)))
      : 1 - Math.pow(1 - raw, 3.8)
    const eased = THREE.MathUtils.clamp(rawEased, 0, 1)

    const targetX = cameraTween.fromTargetX + (cameraTween.toTargetX - cameraTween.fromTargetX) * eased
    const targetY = cameraTween.fromTargetY + (cameraTween.toTargetY - cameraTween.fromTargetY) * eased
    const targetZ = cameraTween.fromTargetZ + (cameraTween.toTargetZ - cameraTween.fromTargetZ) * eased
    const fov = cameraTween.fromFov + (cameraTween.toFov - cameraTween.fromFov) * eased

    controls.target.set(targetX, targetY, targetZ)

    if (cameraTween.shuttleCurve) {
      cameraTween.shuttleCurve.getPoint(eased, shuttleSamplePos)
      camera.position.copy(shuttleSamplePos)
      camera.lookAt(controls.target)
      const bank = Math.sin(raw * Math.PI) * Math.sin(raw * Math.PI * 2) * 0.026
      camera.rotateZ(bank)

      if (shuttleMotes && shuttleMotePositions) {
        const moteMat = shuttleMotes.material as THREE.PointsMaterial
        const fadeIn = Math.min(1, raw / 0.14)
        const fadeOut = raw > 0.65 ? Math.max(0, 1 - (raw - 0.65) / 0.28) : 1
        moteMat.opacity = fadeIn * fadeOut * 0.68
        const posAttr = shuttleMotes.geometry.getAttribute('position') as THREE.BufferAttribute
        for (let i = 0; i < posAttr.count; i++) {
          let z = shuttleMotePositions[i * 3 + 2] + delta * 1.45
          if (z > 9.0) z = 0.6
          shuttleMotePositions[i * 3 + 2] = z
        }
        posAttr.needsUpdate = true
      }
    } else {
      const az = cameraTween.fromAzimuth + (cameraTween.toAzimuth - cameraTween.fromAzimuth) * eased
      const rad = cameraTween.fromRadius + (cameraTween.toRadius - cameraTween.fromRadius) * eased
      const y = cameraTween.fromY + (cameraTween.toY - cameraTween.fromY) * eased + Math.sin(raw * Math.PI) * cameraTween.arcLift
      camera.position.set(targetX + Math.sin(az) * rad, y, targetZ + Math.cos(az) * rad)
      camera.lookAt(controls.target)
    }

    if (Math.abs(camera.fov - fov) > 0.02) {
      camera.fov = fov
      camera.updateProjectionMatrix()
    }

    if (cameraTween.isIntro && raw >= 0.84 && !introSettled.value) {
      introSettled.value = true
    }
    if (cameraTween.isCinematicDive && raw >= 0.92) {
      finishCinematicFlyIn()
    }
    if (raw >= 1) {
      introSettled.value = true
      flyInActive.value = false
      if (shuttleMotes) shuttleMotes.visible = false
      finishCinematicFlyIn()
      cameraTween = null
      controls.enabled = true
      controls.update()
    }
  } else {
    controls.update()
  }

  const effectiveSpeakerId = ttsState.speakingRoleId ?? props.activeRoleId

  for (const [rig, exit] of departing) {
    const progress = reducedMotion.matches ? 0 : exit.progress - (time-exit.time)/leavingDuration
    if (progress <= 0) releaseSeat(rig)
    else {
      rig.expression.set(0,0,0,0)
      placeAtSeat(rig, progress, exit.progress >= .98)
    }
  }

  for (const [roleId, rig] of people) {
    const action = resolveAction(roleId, rig, time)
    const voice = ttsState.utterance
    const emotion = voice ? (voice.role === roleId ? replyMood(voice.emotion) : 'neutral')
      : props.roleEmotions[roleId] ?? 'neutral'
    const p = tSec + rig.phase
    const isActiveOrTts = effectiveSpeakerId === roleId

    // Pulse per-role floor ring and desktop nameplate strip when active/speaking
    const targetRingOpacity = isActiveOrTts
      ? 0.68 + Math.sin(tSec * 2.8) * 0.16
      : props.thinkingRoleId === roleId
        ? 0.44 + Math.sin(tSec * 3.4) * 0.12
        : 0.2
    rig.floorRingMat.opacity = THREE.MathUtils.damp(rig.floorRingMat.opacity, targetRingOpacity, 4.5, delta)
    const targetEmissive = isActiveOrTts ? 0.9 + Math.sin(tSec * 3.1) * 0.22 : 0.28
    rig.nameplateStripMat.emissiveIntensity = THREE.MathUtils.damp(
      rig.nameplateStripMat.emissiveIntensity,
      targetEmissive,
      4.5,
      delta,
    )

    if (rig.fromSeat) {
      const from = rig.fromSeat
      const mix = reducedMotion.matches ? 1 : THREE.MathUtils.smoothstep(time - from.time, 0, 420)
      rig.group.rotation.y = from.yaw + shortestYaw(from.yaw, rig.baseRotY) * mix
      rig.group.position.set(0, 0, -rig.seatPos.length()).applyQuaternion(rig.group.quaternion)
      if (mix === 1) rig.fromSeat = undefined
    } else {
      rig.group.position.copy(rig.seatPos)
    }

    rig.worldSeat.seatPos.copy(rig.group.position).applyQuaternion(turntable.quaternion)
    let targetYaw = 0
    const partnerId = effectiveSpeakerId && effectiveSpeakerId !== roleId
      ? effectiveSpeakerId
      : (effectiveSpeakerId === roleId && props.linkFromRoleId && props.linkFromRoleId !== roleId
          ? props.linkFromRoleId
          : (props.thinkingRoleId && props.thinkingRoleId !== roleId ? props.thinkingRoleId : undefined))
    if (partnerId) {
      const partner = people.get(partnerId)
      if (partner) {
        const worldAngle = Math.atan2(partner.seatPos.x - rig.seatPos.x, partner.seatPos.z - rig.seatPos.z)
        let rel = worldAngle - rig.baseRotY
        while (rel > Math.PI) rel -= Math.PI * 2
        while (rel < -Math.PI) rel += Math.PI * 2
        targetYaw = THREE.MathUtils.clamp(rel, -0.88, 0.88)
      }
    } else if (action === 'speaking') {
      targetYaw = Math.sin(tSec * 0.55 + rig.phase) * 0.16
    }

    poseFace(rig.expression, speech.sample(roleId,time), emotion, rig.phase, time, delta,
      reducedMotion.matches || rig.progress < .86)
    const motionTurn = voice ? 'tts:' + voice.key : props.turnId ?? props.speechBubble?.turnId ?? props.sceneKey
    // Do not spend the opening beat while the arm rig is still walking in.
    const seated = rig.progress >= .98
    perform(rig, seated ? action : 'idle', emotion, motionTurn, targetYaw, time, delta, reducedMotion.matches)
    placeAtSeat(rig, reducedMotion.matches ? 1 : THREE.MathUtils.clamp((time-rig.enteredAt)/seatingDuration, 0, 1))
  }

  // Update tabletop speaker focus halo (colored dynamically per speaking persona!)
  if (speakerHalo && speakerHaloMat) {
    const showHalo = !flyInActive.value && props.cameraMode !== 'student-third-person' && props.cameraMode !== 'setup-invite'
    const focalId = showHalo ? (effectiveSpeakerId ?? props.thinkingRoleId) : undefined
    const focalRig = focalId ? people.get(focalId) : undefined
    const targetOpacity = focalRig
      ? (effectiveSpeakerId ? 0.8 + Math.sin(tSec * 2.4) * 0.14 : 0.48)
      : 0
    if (focalRig) {
      speakerHaloPos.x = THREE.MathUtils.damp(speakerHaloPos.x, focalRig.seatPos.x * 0.44, 4.5, delta)
      speakerHaloPos.z = THREE.MathUtils.damp(speakerHaloPos.z, focalRig.seatPos.z * 0.44, 4.5, delta)
      speakerHalo.position.set(speakerHaloPos.x, 0.786, speakerHaloPos.z)
      speakerHaloTargetColor.copy(focalRig.accentColor)
      speakerHaloMat.color.lerp(speakerHaloTargetColor, Math.min(1, delta * 5.2))
      const pulse = 1 + Math.sin(tSec * 2.2) * 0.07
      speakerHalo.scale.set(pulse, pulse, 1)
    }
    speakerHaloOpacity = THREE.MathUtils.damp(speakerHaloOpacity, targetOpacity, 4.2, delta)
    speakerHaloMat.opacity = speakerHaloOpacity
    speakerHalo.visible = speakerHaloOpacity > 0.01
  }

  // Update inter-character conversational handoff arc & traveling bead
  if (dialogueArcCurve && dialogueArcMat && dialogueArcBead && dialogueArcBeadMat) {
    const elapsed = time - dialogueArcStartTime
    const travel = Math.min(1, elapsed / 1250)
    const travelEase = 1 - Math.pow(1 - travel, 3)
    if (!reducedMotion.matches && travel < 1) {
      dialogueArcCurve.getPoint(travelEase, arcBeadPos)
      dialogueArcBead.position.copy(arcBeadPos)
      dialogueArcBead.visible = true
      const beadFade = travel < 0.15 ? travel / 0.15 : (travel > 0.8 ? (1 - travel) / 0.2 : 1)
      dialogueArcBeadMat.opacity = beadFade * 0.94
      dialogueArcMat.opacity = 0.26 + Math.sin(travel * Math.PI) * 0.3
    } else {
      dialogueArcBead.visible = false
      const settle = Math.min(1, Math.max(0, (elapsed - 1250) / 1400))
      dialogueArcMat.opacity = 0.24 * (1 - settle * 0.42) + Math.sin(tSec * 1.8) * 0.03
    }
  }

  // Keep the same framing when a narrow viewport would place the eye through
  // a wall. Correct the render camera only so dragging back stays continuous.
  renderCamera.copy(camera)
  const view = roomView(camera.position, controls.target, worldSeats)
  renderCamera.position.set(view.x, view.y, view.z)
  if (!flyInActive.value) renderCamera.lookAt(controls.target)
  if (view.scale < 1) {
    renderCamera.zoom *= view.scale
    renderCamera.updateProjectionMatrix()
  }
  renderCamera.updateMatrixWorld()
  if (!lightweight && time - lastShadowTime >= 50) {
    renderer.shadowMap.needsUpdate = true
    lastShadowTime = time
  }
  if (!castReady.value) return
  renderer.render(scene, renderCamera)
  updateLabels()
  // A throttled mobile RAF may return before drawing the first complete frame.
  if (!stageState.ready && !disposed) stageState.ready = true
}

function sizeRenderer(width: number, height: number) {
  const budget = lightweight ? 480_000 : 2_000_000
  const scale = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(budget / (width * height)))
  renderer.setDrawingBufferSize(width, height, scale)
}

function handleResize() {
  if (disposed || !host.value || !renderer || !camera) return
  const width = host.value.clientWidth
  const height = host.value.clientHeight
  if (!width || !height) return
  const previousAspect = camera.aspect
  camera.aspect = width / height
  if (!cameraTween) camera.fov = cameraPresetForMode(props.cameraMode).fov
  camera.updateProjectionMatrix()
  sizeRenderer(width, height)
  if (previousAspect === camera.aspect || isUserDragging) return
  if (cameraTween?.isCinematicDive) retargetFlyIn(cameraTween)
  else if (cameraTween || props.cameraMode === 'student-third-person') startCameraTransition(320)
}

function onPointerDown(event: PointerEvent) {
  pointerStart = { x: event.clientX, y: event.clientY }
}

function onPointerMove(event: PointerEvent) {
  if (!host.value || !renderer || !camera) return
  const rect = renderer.domElement.getBoundingClientRect()
  pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1
  pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1
  raycaster.setFromCamera(pointer, renderCamera)
  const hits = raycaster.intersectObjects(peopleGroup.children, true)
  renderer.domElement.style.cursor = hits.length > 0 ? 'pointer' : 'grab'
}

function onPointerUp(event: PointerEvent) {
  if (Math.hypot(event.clientX - pointerStart.x, event.clientY - pointerStart.y) > 8) return
  if (!renderer || !camera) return
  const rect = renderer.domElement.getBoundingClientRect()
  pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1
  pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1
  raycaster.setFromCamera(pointer, renderCamera)
  const hits = raycaster.intersectObjects(peopleGroup.children, true)
  if (!hits.length) return
  let node: THREE.Object3D | null = hits[0].object
  while (node && !node.userData?.roleId) node = node.parent
  const roleId = node?.userData?.roleId as string | undefined
  const role = props.roles.find((r) => r.id === roleId)
  if (role) emit('select', role)
}

function onControlsStart() {
  isUserDragging = true
  if (cameraTween && !cameraTween.isCinematicDive) {
    cameraTween = null
  }
}

function onControlsEnd() {
  isUserDragging = false
  if (followAfterDrag) {
    followAfterDrag = false
    followSpeaker()
  }
}

function onContextLost() {
  if (disposed) return
  // This component is persistent. Keep the roster and controls usable without
  // asking a memory-constrained browser to rebuild the same resources.
  releaseWebGL()
  showFallback()
}

function showFallback() {
  webglFallback.value = true
  introSettled.value = true
  flyInActive.value = false
  finishCinematicFlyIn()
  stageState.ready = true
}

onMounted(async () => {
  if (!host.value) return
  if (!canCreateWebGLContext()) return showFallback()

  const width = host.value.clientWidth || 390
  const height = host.value.clientHeight || 844

  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' })
  } catch {
    return showFallback()
  }

  // Decode the four bodies while the room, controls and lights are built.
  const shellReady = campusSkins.prepare(
    import.meta.env.DEV && props.sceneKey === 'replay:mood' && props.roles.length === 1 ? props.roles[0] : undefined,
  )
  scene = new THREE.Scene()
  scene.background = sky

  camera = new THREE.PerspectiveCamera(46, width / height, 0.04, 60)
  const preset = cameraPresetForMode(props.cameraMode)
  camera.position.set(preset.targetX + Math.sin(preset.azimuth) * preset.radius, preset.y,
    preset.targetZ + Math.cos(preset.azimuth) * preset.radius)
  camera.fov = preset.fov
  camera.updateProjectionMatrix()

  renderer.domElement.className = 'roundtable-canvas'
  renderer.domElement.addEventListener('webglcontextlost', onContextLost)
  // The only transmissive objects are the small water glasses. Keep the
  // primary drawing buffer sharp and quarter the offscreen target area.
  renderer.transmissionResolutionScale = .5
  sizeRenderer(width, height)
  renderer.shadowMap.enabled = !lightweight
  renderer.shadowMap.autoUpdate = false
  renderer.shadowMap.type = THREE.PCFShadowMap
  renderer.toneMapping = THREE.ACESFilmicToneMapping
  host.value.appendChild(renderer.domElement)

  controls = new OrbitControls(camera, renderer.domElement)
  controls.enableDamping = true
  controls.dampingFactor = 0.08
  controls.enablePan = false
  controls.zoomSpeed = 0.65
  controls.minDistance = 2.8
  controls.maxDistance = 12
  controls.minPolarAngle = .96
  controls.maxPolarAngle = Math.PI / 2 - .02
  controls.minAzimuthAngle = -1.15
  controls.maxAzimuthAngle = 1.15
  controls.target.set(preset.targetX, preset.targetY, preset.targetZ)
  controls.addEventListener('start', onControlsStart)
  controls.addEventListener('end', onControlsEnd)
  controls.update()

  // Keep the shadow frustum close to the table. The broad fill lights the
  // faces from the camera side, opposite the high window.
  windowSunLight.position.set(-2.7, 4.25, -6)
  windowSunLight.castShadow = true
  windowSunLight.shadow.mapSize.setScalar(width < 600 ? 768 : 1024)
  windowSunLight.shadow.radius = 3
  windowSunLight.shadow.intensity = .68
  windowSunLight.shadow.camera.near = 1
  windowSunLight.shadow.camera.far = 14
  windowSunLight.shadow.camera.left = -2.25
  windowSunLight.shadow.camera.right = 2.25
  windowSunLight.shadow.camera.top = 2.25
  windowSunLight.shadow.camera.bottom = -2.25
  windowSunLight.shadow.bias = -.00014
  windowSunLight.shadow.normalBias = .004
  bounce.position.set(-4.8, 2.2, 3.65)
  faceLight.position.set(4.3, 3.0, 4.5)
  tableLight.position.set(0, 2.52, .35)
  scene.add(hemiLight, windowSunLight, faceLight, tableLight, bounce)

  const oak = createOakMaps()
  architecture = createSeminarRoom(scene, lightweight, applySceneTheme)
  scene.add(architecture.room)
  turntable = new Turntable(createRealisticTable(oak))
  peopleGroup = turntable.seats
  scene.add(turntable)
  initSceneEffects()
  architecture.setNight(isDarkTheme.value)

  renderer.domElement.addEventListener('pointerdown', onPointerDown)
  renderer.domElement.addEventListener('pointerup', onPointerUp)
  renderer.domElement.addEventListener('pointermove', onPointerMove)

  resizeObserver = new ResizeObserver(handleResize)
  resizeObserver.observe(host.value)

  if (props.flyInToken > 0) {
    startCinematicFlyIn()
  } else {
    introSettled.value = true
  }

  frameId = requestAnimationFrame(animate)

  try {
    const shell = await shellReady
    if (disposed) return
    await Promise.all([architecture.mount(shell), oak.ready])
    if (disposed) return
    castReady.value = true
    rebuildPeople()
    followSpeaker(true)
  } catch (error) {
    if (!disposed) {
      releaseWebGL()
      showFallback()
      console.warn('圆桌资源加载失败，已切换为平面画像', error)
    }
  }
})

watch(isDarkTheme, (dark) => {
  if (webglFallback.value) return
  architecture?.setNight(dark)
})

watch([() => props.roles, () => props.sceneKey], () => {
  if (webglFallback.value) return
  rebuildPeople()
  followSpeaker()
  nextTick(updateLabels)
}, { deep: true })

// Opening the invitation sheet changes the framing once. Subsequent turns
// never start a camera tween. An explicit orbit/zoom remains available.
watch(() => props.cameraMode === 'student-third-person', () => {
  if (webglFallback.value || !camera) return
  if (flyInActive.value && cameraTween?.isCinematicDive) retargetFlyIn(cameraTween)
  else startCameraTransition(700)
})

watch([speaker, () => props.turnId, () => props.cameraMode, () => props.sceneKey], () => {
  if (webglFallback.value) return
  followSpeaker()
  syncDialogueArc()
})

watch(() => props.flyInToken, (val, prev) => {
  if (val && val !== prev) {
    startCinematicFlyIn()
  }
})

// The persistent stage can stay mounted for the entire session after a
// failed model load. Stop pending downloads and release its GPU resources now.
function releaseWebGL() {
  if (disposed) return
  disposed = true
  castReady.value = false
  cancelAnimationFrame(frameId)
  resizeObserver?.disconnect()
  if (controls) {
    controls.removeEventListener('start', onControlsStart)
    controls.removeEventListener('end', onControlsEnd)
    controls.dispose()
  }
  finishCinematicFlyIn()
  clearDialogueArc()
  softGlowTexture?.dispose()
  haloTexture?.dispose()
  if (shuttleMotes) {
    shuttleMotes.geometry.dispose()
    ;(shuttleMotes.material as THREE.Material).dispose()
  }
  if (speakerHalo) {
    speakerHalo.geometry.dispose()
    speakerHaloMat?.dispose()
  }
  dialogueArcBeadMat?.dispose()
  campusSkins.dispose()
  architecture?.dispose()
  if (renderer) {
    renderer.domElement.removeEventListener('webglcontextlost', onContextLost)
    renderer.domElement.removeEventListener('pointerdown', onPointerDown)
    renderer.domElement.removeEventListener('pointerup', onPointerUp)
    renderer.domElement.removeEventListener('pointermove', onPointerMove)
    disposeObject(scene)
    scene.clear()
    renderer.renderLists?.dispose()
    renderer.dispose()
    renderer.domElement.remove()
  }
  people.clear()
  departing.clear()
  labelElements.clear()
  lineElements.clear()
}

onUnmounted(() => {
  stageState.ready = false
  releaseWebGL()
})
</script>

<template>
  <div
    ref="host"
    class="roundtable-scene"
    :class="{
      'is-flyin-active': flyInActive,
      'is-dark-scene': isDarkTheme,
      'is-2d-fallback': webglFallback,
    }"
    role="region"
    aria-label="师生研讨圆桌舞台"
  >
    <!-- High-Craft 2D Architectural Seminar Room Fallback (Zero-Error when WebGL is unavailable) -->
    <div v-if="webglFallback" class="rt-fallback-stage" :class="{ 'is-setup-invite': cameraMode === 'setup-invite' || cameraMode === 'student-third-person' }">
      <div class="rt-fallback-canvas-wrap">
        <svg class="rt-fallback-svg" viewBox="0 0 500 400" preserveAspectRatio="xMidYMid meet" aria-hidden="true">
          <defs>
            <radialGradient id="rt-oak-grad" cx="46%" cy="38%" r="64%">
              <stop offset="0%" :stop-color="isDarkTheme ? '#6d563f' : '#e6cfb2'" />
              <stop offset="60%" :stop-color="isDarkTheme ? '#54402d' : '#cfa981'" />
              <stop offset="100%" :stop-color="isDarkTheme ? '#3c2d1f' : '#b78e64'" />
            </radialGradient>
            <radialGradient id="rt-room-glow" cx="50%" cy="46%" r="55%">
              <stop offset="0%" :stop-color="isDarkTheme ? 'rgba(77, 163, 255, 0.16)' : 'rgba(0, 113, 227, 0.12)'" />
              <stop offset="100%" stop-color="rgba(0, 0, 0, 0)" />
            </radialGradient>
          </defs>

          <!-- Subtle Architectural Studio Floor & Glass Mullions -->
          <rect x="0" y="0" width="500" height="400" fill="url(#rt-room-glow)" />
          <g :stroke="isDarkTheme ? 'rgba(148,163,184,0.1)' : 'rgba(15,23,42,0.06)'" stroke-width="1">
            <line x1="80" y1="24" x2="80" y2="128" />
            <line x1="190" y1="24" x2="190" y2="128" />
            <line x1="310" y1="24" x2="310" y2="128" />
            <line x1="420" y1="24" x2="420" y2="128" />
            <line x1="40" y1="128" x2="460" y2="128" />
          </g>

          <!-- Outer Seating Orbit Guide -->
          <ellipse
            cx="250"
            cy="206"
            rx="150"
            ry="114"
            fill="none"
            :stroke="isDarkTheme ? 'rgba(148,163,184,0.16)' : 'rgba(15,23,42,0.08)'"
            stroke-width="1.2"
            stroke-dasharray="4 6"
          />

          <!-- Oak Circular Seminar Table -->
          <ellipse
            cx="250"
            cy="216"
            rx="98"
            ry="62"
            :fill="isDarkTheme ? 'rgba(0,0,0,0.45)' : 'rgba(15,23,42,0.12)'"
          />
          <ellipse
            cx="250"
            cy="206"
            rx="96"
            ry="60"
            fill="url(#rt-oak-grad)"
            :stroke="isDarkTheme ? 'rgba(255,235,205,0.22)' : 'rgba(255,255,255,0.72)'"
            stroke-width="2"
          />
          <ellipse
            cx="250"
            cy="206"
            rx="78"
            ry="46"
            fill="none"
            :stroke="isDarkTheme ? 'rgba(255,235,205,0.12)' : 'rgba(120,82,45,0.16)'"
            stroke-width="1"
          />

          <!-- Center Table Brand Ring -->
          <circle
            cx="250"
            cy="206"
            r="15"
            :fill="isDarkTheme ? 'rgba(15,23,42,0.45)' : 'rgba(255,255,255,0.42)'"
            :stroke="fallbackActiveSeat?.theme.accent || 'var(--accent)'"
            stroke-width="1.8"
          />
          <circle
            cx="250"
            cy="206"
            r="5"
            :fill="fallbackActiveSeat?.theme.accent || 'var(--accent)'"
          />

          <!-- Active Speaker Tabletop Pulse Halo -->
          <circle
            v-if="fallbackActiveSeat"
            :cx="Math.round(250 + (fallbackActiveSeat.svgX - 250) * 0.44)"
            :cy="Math.round(206 + (fallbackActiveSeat.svgY - 206) * 0.44)"
            r="22"
            :fill="fallbackActiveSeat.theme.accent"
            opacity="0.22"
            class="rt-2d-halo-pulse"
          />

          <!-- Inter-Character Conversational Arc -->
          <g v-if="fallbackDialogueArc">
            <path
              :d="fallbackDialogueArc.path"
              fill="none"
              :stroke="fallbackDialogueArc.color"
              stroke-width="2.5"
              stroke-linecap="round"
              stroke-dasharray="6 4"
              opacity="0.82"
              class="rt-2d-arc"
            />
          </g>

          <!-- Connector Lines from Seats to Table -->
          <line
            v-for="seat in fallbackSeats"
            :key="`fl-${seat.role.id}`"
            :x1="seat.svgX"
            :y1="seat.svgY"
            :x2="Math.round(250 + (seat.svgX - 250) * 0.56)"
            :y2="Math.round(206 + (seat.svgY - 206) * 0.56)"
            :stroke="seat.theme.accent"
            stroke-width="1.5"
            opacity="0.34"
          />
        </svg>

        <!-- Interactive 2D Seated Role Nodes & Nameplates -->
        <div v-show="labelsVisible" class="rt-fallback-seats">
          <button
            v-for="seat in fallbackSeats"
            :key="`fs-${seat.role.id}`"
            type="button"
            class="roundtable-person-label rt-role-pill rt-2d-seat-pill"
            :style="{
              ...roleLabelStyle(seat.role),
              left: `${seat.xPct}%`,
              top: `${seat.yPct}%`,
            }"
            :class="{
              'is-speaking': activeRoleId === seat.role.id || ttsState.speakingRoleId === seat.role.id,
              'is-thinking': thinkingRoleId === seat.role.id && activeRoleId !== seat.role.id,
              'is-addressed': linkFromRoleId === seat.role.id && activeRoleId && activeRoleId !== seat.role.id && linkToRoleId === activeRoleId,
            }"
            :aria-label="`查看${seat.role.name}画像与发言`"
            @click="emit('select', seat.role)"
          >
            <span class="rt-role-avatar-ring">
              <img v-if="avatarImage(seat.role)" class="avatar-img avatar-xs" :src="avatarImage(seat.role)" :alt="seat.role.name" />
              <span v-else class="avatar-circle avatar-xs rt-role-fallback" aria-hidden="true">{{ seat.shortName.slice(0, 1) }}</span>
            </span>
            <span class="rt-role-copy">
              <span class="roundtable-person-name">{{ seat.shortName }}</span>
              <span class="rt-role-stance">
                <i class="rt-stance-dot" aria-hidden="true" />
                <span>{{ seat.stance }}</span>
              </span>
            </span>
            <span
              v-if="(activeRoleId === seat.role.id && speechBubble) || ttsState.speakingRoleId === seat.role.id"
              class="rt-speaking-wave"
              aria-hidden="true"
            >
              <i />
              <i />
              <i />
            </span>
          </button>
        </div>
      </div>

      <!-- Docked Rich Speech Bubble in 2D Stage (Clean, Zero Overlap, TTS + RAG Clickable) -->
      <Transition name="bubble-pop">
        <div
          v-if="labelsVisible && speechBubble && bubbleTheme"
          :key="`fb-${speechBubble.turnId}`"
          class="roundtable-speech-bubble rt-rich-bubble rt-2d-bubble liquid-glass"
          :style="{
            '--role-accent': bubbleTheme.accent,
            '--role-soft': isDarkTheme ? bubbleTheme.darkSoftBg : bubbleTheme.softBg,
            '--role-border': bubbleTheme.border,
          }"
          role="region"
          :aria-label="`${shortRoleName(speechBubble.roleName)}的发言`"
        >
          <span class="rt-bubble-accent-bar" aria-hidden="true" />

          <div class="rt-bubble-head">
            <div class="rt-bubble-speaker-meta">
              <span class="rt-bubble-dot" aria-hidden="true" />
              <span class="rt-bubble-name">{{ shortRoleName(speechBubble.roleName) }}</span>
              <span
                v-if="bubbleActionBadge"
                class="rt-bubble-badge"
                :style="{
                  color: bubbleActionBadge.accent,
                  background: isDarkTheme ? bubbleActionBadge.darkSoftBg : bubbleActionBadge.softBg,
                }"
              >
                {{ bubbleActionBadge.shortLabel }}
              </span>
            </div>

            <div class="rt-bubble-head-right">
              <span class="rt-bubble-seq" :class="{ 'is-supplement': speechBubble.isSupplement }">
                第 {{ speechBubble.round ?? speechBubble.seq }} 轮
              </span>
              <button
                v-if="ttsState.supported"
                type="button"
                class="rt-bubble-tts-btn"
                :class="{ 'is-playing': isBubbleSpeaking }"
                :aria-label="isBubbleSpeaking ? '停止语音播报' : `用${bubbleTheme.voiceProfile.toneLabel}声线朗读`"
                :title="isBubbleSpeaking ? '停止朗读' : `朗读（${bubbleTheme.voiceProfile.toneLabel}声线）`"
                @click.stop="toggleBubbleTts"
              >
                <AppIcon :icon="isBubbleSpeaking ? Stop : VolumeHigh" />
              </button>
            </div>
          </div>

          <button
            type="button"
            class="rt-bubble-body-hit"
            @click="emit('bubbleClick', speechBubble)"
          >
            <SpeechBlocks class="rt-bubble-text" preview="stage" :student="speechBubble.student" :highlights="speechBubble.highlightSpans?.length ? speechBubble.highlightSpans : speechBubble.highlights" :text="speechBubble.text" />
          </button>

          <button
            v-if="(speechBubble.evidenceCount ?? 0) > 0"
            type="button"
            class="rt-bubble-evidence-btn"
            @click.stop="emit('bubbleEvidenceClick', speechBubble, $event)"
          >
            <AppIcon :icon="FileText" />
            <span class="rt-bubble-ev-label">
              引用 {{ speechBubble.evidenceCount }} 份依据<template v-if="speechBubble.firstEvidenceLabel"> · {{ speechBubble.firstEvidenceLabel }}</template>
            </span>
            <AppIcon :icon="ArrowRight" />
          </button>
        </div>
      </Transition>
    </div>

    <!-- Native 3D WebGL Roundtable Overlays -->
    <template v-else>
      <div v-if="flyInActive" class="cinematic-flyin-vignette" aria-hidden="true" />
      <svg v-show="labelsVisible" class="roundtable-connectors" :class="{ 'is-settled': introSettled }" aria-hidden="true">
        <line
          v-for="role in roles"
          :key="role.id"
          :ref="(element) => setLineElement(role.id, element)"
          :stroke="themeForRole(role).accent"
        />
        <line
          ref="bubbleConnectorEl"
          class="rt-bubble-connector"
          :stroke="bubbleTheme?.accent || 'var(--accent)'"
        />
      </svg>
      <div v-show="labelsVisible" class="roundtable-labels" :class="{ 'is-settled': introSettled }" :inert="!labelsVisible">
        <button
          v-for="role in roles"
          :key="role.id"
          :ref="(element) => setLabelElement(role.id, element)"
          type="button"
          class="roundtable-person-label rt-role-pill"
          :style="roleLabelStyle(role)"
          :class="{
            'is-speaking': activeRoleId === role.id || ttsState.speakingRoleId === role.id,
            'is-thinking': thinkingRoleId === role.id && activeRoleId !== role.id,
            'is-addressed': linkFromRoleId === role.id && activeRoleId && activeRoleId !== role.id && linkToRoleId === activeRoleId,
          }"
          :aria-label="`查看${role.name}画像与发言`"
          @click="emit('select', role)"
        >
          <span class="rt-role-avatar-ring">
            <img v-if="avatarImage(role)" class="avatar-img avatar-xs" :src="avatarImage(role)" :alt="role.name" />
            <span v-else class="avatar-circle avatar-xs rt-role-fallback" aria-hidden="true">{{ role.name.slice(0, 1) }}</span>
          </span>
          <span class="rt-role-copy">
            <span class="roundtable-person-name">{{ shortRoleName(role.name) }}</span>
            <span class="rt-role-stance">
              <i class="rt-stance-dot" aria-hidden="true" />
              <span>{{ shortStanceLabel(role) }}</span>
            </span>
          </span>
          <span
            v-if="(activeRoleId === role.id && speechBubble) || ttsState.speakingRoleId === role.id"
            class="rt-speaking-wave"
            aria-hidden="true"
          >
            <i />
            <i />
            <i />
          </span>
        </button>

        <div
          v-if="thinkingRoleId"
          ref="thinkingEl"
          class="roundtable-thinking-bubbles"
          aria-label="正在思考"
        >
          <span class="thought-bubble thought-bubble-1" />
          <span class="thought-bubble thought-bubble-2" />
          <span class="thought-bubble thought-bubble-3" />
        </div>

        <Transition name="bubble-pop">
          <div
            v-if="speechBubble && bubbleTheme"
            :key="speechBubble.turnId"
            ref="bubbleEl"
            class="roundtable-speech-bubble rt-rich-bubble rt-seat-note liquid-glass"
            :style="{
              '--role-accent': bubbleTheme.accent,
              '--role-soft': isDarkTheme ? bubbleTheme.darkSoftBg : bubbleTheme.softBg,
              '--role-border': bubbleTheme.border,
            }"
            role="region"
            :aria-label="`${shortRoleName(speechBubble.roleName)}的发言`"
          >
            <span class="rt-bubble-accent-bar" aria-hidden="true" />

            <div class="rt-bubble-head">
              <div class="rt-bubble-speaker-meta">
                <span class="rt-bubble-dot" aria-hidden="true" />
                <span class="rt-bubble-name">{{ shortRoleName(speechBubble.roleName) }}</span>
                <span
                  v-if="bubbleActionBadge"
                  class="rt-bubble-badge"
                  :style="{
                    color: bubbleActionBadge.accent,
                    background: isDarkTheme ? bubbleActionBadge.darkSoftBg : bubbleActionBadge.softBg,
                  }"
                >
                  {{ bubbleActionBadge.shortLabel }}
                </span>
              </div>

              <div class="rt-bubble-head-right">
                <button
                  v-if="(speechBubble.evidenceCount ?? 0) > 0"
                  type="button"
                  class="rt-seat-source"
                  :title="speechBubble.firstEvidenceLabel"
                  @click.stop="emit('bubbleEvidenceClick', speechBubble, $event)"
                >
                  <AppIcon :icon="FileText" />{{ speechBubble.evidenceCount }} 份依据
                </button>
                <span class="rt-bubble-seq" :class="{ 'is-supplement': speechBubble.isSupplement }">
                  第 {{ speechBubble.round ?? speechBubble.seq }} 轮
                </span>
                <button
                  v-if="ttsState.supported"
                  type="button"
                  class="rt-bubble-tts-btn"
                  :class="{ 'is-playing': isBubbleSpeaking }"
                  :aria-label="isBubbleSpeaking ? '停止语音播报' : `用${bubbleTheme.voiceProfile.toneLabel}声线朗读`"
                  :title="isBubbleSpeaking ? '停止朗读' : `朗读（${bubbleTheme.voiceProfile.toneLabel}声线）`"
                  @click.stop="toggleBubbleTts"
                >
                  <AppIcon :icon="isBubbleSpeaking ? Stop : VolumeHigh" />
                </button>
              </div>
            </div>

            <button
              type="button"
              class="rt-bubble-body-hit"
              aria-label="查看完整发言"
              @click="emit('bubbleClick', speechBubble)"
            >
              <span class="rt-seat-headline">{{ speechBubble.headline || speechBubble.text }}</span>
            </button>

            <span class="rt-bubble-tail" aria-hidden="true" />
          </div>
        </Transition>
      </div>
    </template>
  </div>
</template>
