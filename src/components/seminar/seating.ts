import { MathUtils, Quaternion, Vector3, type Object3D } from 'three'
import { lower, rise } from './capture'

export const seatingDuration = 3380
export const leavingDuration = 3130
const arrival = .38
const { smoothstep, smootherstep, clamp } = MathUtils
const up = new Vector3(0, 1, 0)
const forward = new Vector3(0, 0, 1)

// Retain the acceleration and brief settle of CMU 143_18. The rise clip
// is stored upright first so both timelines use a seated coordinate of 1.
function capture(p: number, leaving: boolean) {
  const clip = leaving ? rise : lower
  const frame = clamp((p-arrival)/(.84-arrival),0,1)*(clip.length-1)
  const i = Math.min(Math.floor(frame),clip.length-2)
  const t = frame-i
  const a = clip[Math.max(i-1,0)], b = clip[i], c = clip[i+1], d = clip[Math.min(i+2,clip.length-1)]
  return b.map((v,k) => v + .5*t*((c[k]-a[k]) + t*((2*a[k]-5*v+4*c[k]-d[k]) +
    t*(3*(v-c[k])+d[k]-a[k]))))
}

// Positive Z faces the tabletop. Rise along the same path as sitting, then
// pivot into the aisle. An interrupted arrival can retrace a partial step.
export function seatPath(progress: number, leaving = false) {
  const p = clamp(progress, 0, 1)
  const walk = Math.min(.49,p*.49/arrival)
  const stride = smoothstep(walk,0,.29)
  const sideways = smoothstep(walk,.18,.49)
  const motion = capture(p, leaving)
  const sit = clamp(motion[0],0,1)
  const tuck = smootherstep(p,.81,.995)
  const weight = smoothstep(p,.27,.43) * (1-smootherstep(p,.73,.89))
  const lean = motion[2]*.59*weight
  return {
    x: .47*(1-sideways) + Math.sin(Math.PI*walk/.49)*.008,
    z: -.65*(1-stride) - .247*motion[1] + .247*tuck,
    yaw: leaving ? Math.PI * (1-smoothstep(walk,.11,.49)) :
      -.61 * Math.sin(Math.PI * smoothstep(walk, .02, .49)),
    chair: -.04 - .247*(1-tuck) - .24*(1-smoothstep(p,.32,.50))
      + (leaving ? .42*(1-smoothstep(walk,.065,.265)) : 0),
    sit, lean, tuck, motion, weight, walk,
    gesture: smootherstep(p,.927,1),
    opacity: smoothstep(p, .01, .15),
    furniture: smoothstep(p, 0, .15),
  }
}

// Analytic two-link inverse kinematics. Orientations are absolute offsets from
// the imported rest frame. The local rotations are derived in participant.ts.
export function solveKnee(start: Vector3, goal: Vector3, thigh: number, calf: number,
  knee: Vector3, direction: Vector3) {
  direction.subVectors(goal, start)
  const distance = clamp(direction.length(), Math.abs(thigh-calf)+.0001, thigh+calf-.0001)
  direction.normalize()
  const along = (distance*distance + thigh*thigh - calf*calf) / (2*distance)
  const reach = Math.sqrt(Math.max(0, thigh*thigh - along*along))
  knee.copy(forward).addScaledVector(direction, -direction.z).normalize()
    .multiplyScalar(reach).addScaledVector(direction, along).add(start)
  return knee
}

export function joint(node: Object3D) {
  const bind = node.getWorldQuaternion(new Quaternion())
  const inverseParent = node.parent!.getWorldQuaternion(new Quaternion()).invert()
  const pos = node.getWorldPosition(new Vector3())
  const delta = new Quaternion()
  const rotation = new Quaternion()
  function apply(parent?: Quaternion) {
    rotation.copy(delta)
    if (parent) rotation.premultiply(temp.copy(parent).invert())
    node.quaternion.copy(inverseParent).multiply(rotation).multiply(bind).normalize()
  }
  const temp = new Quaternion()
  return { node, pos, delta, apply }
}

export function strideFoot(progress: number, side: number, out: Vector3, leaving = false) {
  progress = Math.min(.49, progress*.49/arrival)
  if (leaving && progress < .49) {
    // Keep the support foot still while the other foot steps around the chair.
    const left = side===1
    const a = 1-smoothstep(progress, left ? .38 : .29, left ? .49 : .40)
    const b = 1-smoothstep(progress, left ? .20 : .105, left ? .31 : .22)
    const c = left ? 1-smoothstep(progress,.017,.123) : 0
    const x = left ? .085*a + .192*b : .445*a + .245*b
    const z = left ? .03-.116*a-.117*b-.486*c : .03+.068*a-.579*b
    const lift = .043 * (Math.sin(Math.PI*a)+Math.sin(Math.PI*b)+Math.sin(Math.PI*c))
    return out.set(x,lift,z)
  }
  // One foot remains planted through each weight transfer. Feet cross the
  // aisle in two beats, stop in front of the seat, then slide in with it.
  const left = side === 1
  const a = smoothstep(progress, left ? .00 : .09, left ? .15 : .245)
  const b = smoothstep(progress, left ? .28 : .175, left ? .46 : .34)
  const x = left ? .47*(1-b) : .47 - .14*a - .33*b
  const z = -.64 + (left ? .45 : .60)*a + (left ? .22 : .07)*b
  const lift = .044 * (Math.sin(Math.PI*a) + Math.sin(Math.PI*b))
  return out.set(x, lift, z)
}

export function turnOffset(yaw: number, value: Vector3) {
  return value.applyAxisAngle(up, -yaw)
}
