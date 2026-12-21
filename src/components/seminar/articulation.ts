import { MathUtils, type Vector4 } from 'three'
import type { CharacterEmotion } from '../../services/stageState'

// Retarget the six visemes from feature/model to jaw opening, spreading and
// projection. Use a consonant closure before the vowel for Mandarin b/p/m.
export const visemes = {
  viseme_A: [.76, .1, 0],
  viseme_I: [.21, .76, 0],
  viseme_U: [.26, -.59, .86],
  viseme_E: [.38, .43, .04],
  viseme_O: [.57, -.55, .77],
  viseme_MBP: [0, -.08, 0],
} as const
export type Shape = keyof typeof visemes

export function vowel(sound: string): Shape | undefined {
  if (/^[\s，。,.、…!?！？：；:;“”‘’「」()（）—]+$/u.test(sound)) return
  if (/^(?:yu|[jqx]u)/.test(sound) && !sound.includes('a')) return 'viseme_U'
  if (sound.includes('a')) return 'viseme_A'
  if (sound.includes('o')) return 'viseme_O'
  if (sound.includes('e')) return 'viseme_E'
  if (/[uüv]/.test(sound)) return 'viseme_U'
  if (sound.includes('i')) return 'viseme_I'
  return 'viseme_E'
}

export interface SpeechSource {
  key: string
  role: string
  text: string
  rate: number
  started: number
  spoken: boolean
}

export function createArticulation() {
  let active: SpeechSource | undefined
  let sounds: string[] = []
  let boundaryIndex = 0
  let boundaryTime = 0

  async function setSpeech(source?: SpeechSource) {
    if (source && active?.key === source.key && active.text === source.text) return
    active = source
    boundaryIndex = 0
    boundaryTime = source?.started ?? 0
    sounds = []
    if (!source) return
    // Silent previews settle after a short excerpt. Real narration runs for
    // the utterance duration and stops when the browser signals completion.
    const span = source.spoken ? source.text.length : Math.min(32,source.text.length)
    // The dictionary is lazy and local. A late chunk must not revive an old turn.
    const { pinyin } = await import('pinyin-pro')
    if (active !== source) return
    const syllables = pinyin(source.text.slice(0,span),{type:'array',toneType:'none',nonZh:'spaced'})
    // Web Speech reports UTF-16 offsets. Keep surrogate pairs aligned.
    let offset = 0
    for (const glyph of source.text.slice(0,span)) {
      const sound = syllables[offset++]?.toLowerCase() ?? glyph
      for (let i=0; i<glyph.length; i++) sounds.push(sound)
    }
  }

  function boundary(index: number, now: number) {
    if (!active?.spoken || index < boundaryIndex || index >= active.text.length) return
    boundaryIndex = index
    boundaryTime = now
  }

  function sample(role: string, now: number) {
    if (!active || role !== active.role || !sounds.length || now < active.started) return
    // Browsers without boundary callbacks still animate at the selected rate.
    const interval = (active.spoken ? 208 : 162) / active.rate
    const phase = Math.max(0,now-boundaryTime)/interval
    const index = boundaryIndex + Math.floor(phase)
    if (index >= sounds.length) return
    const sound = sounds[index]
    const t = phase % 1
    const shape = /^[bpm]/.test(sound) && t < .26 ? 'viseme_MBP' : vowel(sound)
    if (!shape) return
    return { shape, amount: .28 + .72 * Math.sin(Math.PI*t) }
  }
  return { setSpeech, boundary, sample }
}

type SpeechFrame = ReturnType<ReturnType<typeof createArticulation>['sample']>

export function poseFace(value: Vector4, frame: SpeechFrame, emotion: CharacterEmotion,
  phase: number, now: number, dt: number, still: boolean) {
  if (still) {
    value.set(0,0,0,0)
    return
  }
  const blink = (now+phase*831)%(3850+phase*291)
  const lid = MathUtils.smoothstep(blink,0,78) * (1-MathUtils.smoothstep(blink,78,193))
  const [open,spread,round] = frame ? visemes[frame.shape] : [0,0,0]
  const strength = frame?.amount ?? 0
  const smile = emotion === 'warm' ? .15 : emotion === 'inspired' ? .21 : emotion === 'concerned' ? -.065 : 0
  value.set(
    MathUtils.damp(value.x, open*strength, 31, dt),
    MathUtils.damp(value.y, spread*strength+smile, 24, dt),
    MathUtils.damp(value.z, round*strength, 27, dt),
    lid,
  )
}
