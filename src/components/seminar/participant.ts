import { type Texture, Euler, Group, MathUtils, MeshStandardMaterial, Object3D, Quaternion, SkinnedMesh, Sphere, Vector3 } from 'three'
import { clone } from 'three/addons/utils/SkeletonUtils.js'
import { anatomicalParticipant } from './anatomy'
import { bindFace } from './face'
import { joint, seatPath, solveKnee, strideFoot, turnOffset } from './seating'

// Gesture curves live in the seated person's coordinate system. Each imported
// armature has its own bone axes, proportions and rest orientation.
function controls() {
  return {
    torso: new Object3D(), neck: new Object3D(), head: new Object3D(),
    leftArm: new Object3D(), rightArm: new Object3D(),
    leftForearm: new Object3D(), rightForearm: new Object3D(), rightHand: new Object3D(),
  }
}
export type GestureControls = ReturnType<typeof controls>
const sizes: Record<string, number> = { 'student-f': .87, 'student-m': .92, 'teacher-f': .89, 'teacher-m': .94 }
const axisX = new Vector3(1,0,0)
const axisZ = new Vector3(0,0,1)
const { lerp, smoothstep, smootherstep } = MathUtils

export function createParticipant(template: Group, model: string, cloth: number[], textile?: Texture) {
  const object = clone(template) as Group
  object.updateMatrixWorld(true)
  const mesh = object.getObjectByProperty('isSkinnedMesh', true)
  if (!(mesh instanceof SkinnedMesh) || !(mesh.material instanceof MeshStandardMaterial)) {
    throw new Error('人物模型需要骨架和标准材质')
  }
  if (mesh.skeleton.getBoneByName('L5')) return anatomicalParticipant(object,model,controls(),cloth,textile)
  const material = mesh.material.clone()
  mesh.material = material
  const seated = !!mesh.skeleton.getBoneByName('hips')
  const expression = bindFace(material,model,cloth,textile,seated)
  material.envMapIntensity = .74
  mesh.castShadow = mesh.receiveShadow = true
  mesh.frustumCulled = false
  mesh.userData.castInstance = true
  const scale = seated ? 1.04 : sizes[model]
  const soleY = seated ? mesh.geometry.boundingBox?.min.y ?? 0 : 0
  const read = (name: string) => {
    const node = mesh.skeleton.getBoneByName(name)
    if (!node) throw new Error(model + ' missing joint ' + name)
    return joint(node)
  }
  const hips = read(seated ? 'hips' : 'Hips')
  const spine = seated ? undefined : read('Spine')
  const midBack = seated ? undefined : read('Spine1')
  const chest = read(seated ? 'chest' : 'Spine2')
  const neck = read(seated ? 'neck' : 'Neck')
  const head = read(seated ? 'head' : 'Head')
  const gestures = controls()
  const limbs = (['Left','Right'] as const).map((side, i) => {
    const limb = (standing: string, sitting: string) => read(seated ? sitting+'_'+side[0] : side+standing)
    const thigh = limb('UpLeg','thigh'), shin = limb('Leg','shin'), foot = limb('Foot','foot')
    const arm = limb('Arm','arm'), elbow = limb('ForeArm','forearm'), hand = limb('Hand','hand')
    const bone = (a: typeof arm,b: typeof arm) => b.pos.clone().sub(a.pos).normalize()
    return {
      sign: i === 0 ? 1 : -1, arm, elbow, hand, thigh, shin, foot,
      target: new Vector3(), sole: new Vector3(),
      femur: thigh.pos.distanceTo(shin.pos), calf: shin.pos.distanceTo(foot.pos),
      upperLength: arm.pos.distanceTo(elbow.pos), foreLength: elbow.pos.distanceTo(hand.pos),
      thighDir: bone(thigh,shin), shinDir: bone(shin,foot),
      upperDir: bone(arm, elbow), lowerDir: bone(elbow, hand), palmDir: seated ? bone(elbow,hand) : bone(hand,read(side+'HandMiddle1')),
      shoulderCue: i === 0 ? gestures.leftArm : gestures.rightArm,
      elbowCue: i === 0 ? gestures.leftForearm : gestures.rightForearm,
    }
  })
  const thighHeight = (limbs[0].thigh.pos.y + limbs[1].thigh.pos.y) * .5
  object.scale.setScalar(scale)
  const knee = new Vector3(), dir = new Vector3(), aim = new Vector3()
  const euler = new Euler(), twist = new Quaternion()
  const shoulder = new Vector3()
  const hit = new Vector3(), sphere = new Sphere()
  // Picking a skinned million-triangle source on every pointer event is expensive.
  mesh.raycast = ({ray,near,far}, hits) => {
    for (const point of [head,neck,spine ?? chest,hips]) {
      point.node.getWorldPosition(sphere.center)
      sphere.radius = point === head ? .16 : .205
      if (!ray.intersectSphere(sphere, hit)) continue
      const distance = ray.origin.distanceTo(hit)
      if (distance>=near && distance<=far) hits.push({distance, point:hit.clone(), object:mesh})
      return
    }
  }
  const grip = new Group()
  limbs[1].hand.node.add(grip)
  grip.position.copy(limbs[1].palmDir).multiplyScalar(.095).applyQuaternion(
    limbs[1].hand.node.getWorldQuaternion(new Quaternion()).invert())
  const face = new Group()
  head.node.add(face)
  face.position.set(0,seated ? .094 : .243,0).applyQuaternion(head.node.getWorldQuaternion(new Quaternion()).invert())

  function pose(progress: number, leaving = false) {
    const path = seatPath(progress,leaving)
    const {sit, lean, gesture, motion, weight, walk} = path
    const walking = 1 - smoothstep(walk,.31,.49)
    const beat = Math.sin(walk * Math.PI * 8) * walking
    // Lower the pelvis just enough for *both* ankles to reach their marks.
    // Clamping the shin alone makes the planted foot float during a long stride.
    // The compact rig starts seated. Recover its standing height from leg length.
    const standingY = seated ? scale*(limbs[0].femur+limbs[0].calf+limbs[0].foot.pos.y-soleY-thighHeight-.014) : -.014
    let rootY = lerp(standingY - .009*beat*beat, .548 - thighHeight*scale, sit)
    object.position.set(path.x, 0, path.z)
    for (const {sign, foot, target, thigh, femur, calf, sole} of limbs) {
      strideFoot(progress,sign,target,leaving)
      target.x += sign * (.103 - .025*sit)
      target.z += .023*sit + .202*path.tuck
      sole.copy(target)
      sole.x += .055*Math.sin(path.yaw)
      sole.z += .055*Math.cos(path.yaw)
      target.y += (foot.pos.y-soleY)*scale + .003
      turnOffset(path.yaw, target.sub(object.position)).divideScalar(scale)
      const across = (target.x-thigh.pos.x)**2 + (target.z-thigh.pos.z)**2
      const maxDrop = Math.sqrt(Math.max(0,(femur+calf-.001)**2 - across))
      rootY = Math.min(rootY, scale*(target.y+maxDrop-thigh.pos.y))
    }
    object.position.y = rootY
    object.rotation.y = path.yaw
    const fading = path.opacity < 1
    if (material.transparent !== fading) {
      material.transparent = fading
      material.depthWrite = !fading
      material.needsUpdate = true
    }
    material.opacity = path.opacity
    const torso = gestures.torso.rotation
    const pitch = torso.x*gesture + lean + .045*walking
    const roll = beat*.026 + motion[3]*weight*.44
    const yaw = torso.y*gesture
    if (spine && midBack) {
      spine.delta.setFromEuler(euler.set(pitch*.58,yaw*.38,roll*.45))
      spine.apply()
      midBack.delta.setFromEuler(euler.set(pitch*.84,yaw*.74,roll*.8))
      midBack.apply(spine.delta)
    }
    chest.delta.setFromEuler(euler.set(pitch,yaw,roll))
    chest.apply(midBack?.delta)
    const nod = MathUtils.clamp(motion[4]-.67,-.24,1.2)*weight
    neck.delta.copy(chest.delta).multiply(twist.setFromEuler(euler.set(-.46*lean+.06*nod,gestures.neck.rotation.y*gesture,0)))
    neck.apply(chest.delta)
    const gaze = gestures.head.rotation
    head.delta.copy(neck.delta).multiply(twist.setFromEuler(euler.set(
      gaze.x*gesture-.29*lean+.053*nod, gaze.y*gesture + (leaving ? .26*Math.sin(path.yaw) : -.5*path.yaw), gaze.z*gesture)))
    head.apply(neck.delta)

    for (const leg of limbs) {
      const {sign, thigh, shin, foot, arm, elbow, hand, elbowCue, shoulderCue} = leg
      const footTarget = leg.target
      footTarget.y -= rootY / scale
      solveKnee(thigh.pos,footTarget,leg.femur,leg.calf,knee,dir)
      thigh.delta.setFromUnitVectors(leg.thighDir,aim.subVectors(knee,thigh.pos).normalize())
      shin.delta.setFromUnitVectors(leg.shinDir,aim.subVectors(footTarget,knee).normalize())
      foot.delta.identity()
      thigh.apply()
      shin.apply(thigh.delta)
      foot.apply(shin.delta)

      // The actor lets both hands hang during the descent. Clear the desk
      // from below only after contact: flex the elbow, then bring it forward.
      const offset = sign === 1 ? 5 : 8
      const lag = sign === 1 ? .027 : -.022
      const reach = smootherstep(progress,.802+lag,.977+lag)
      const fold = smootherstep(progress,.67+lag,.84+lag)
      const swing = beat*sign
      const passing = smoothstep(walk,.15,.26)*(1-smoothstep(walk,.45,.52))
      const upper = lerp(.035+.24*swing-passing*.49, motion[offset], weight)
      const elbowBack = (.18*smoothstep(progress,.43,.58) - .10*fold)*(1-reach)
      const spread = lerp(.16-.12*passing,Math.abs(motion[offset+2])*.70,weight)
      const armPitch = lerp(upper,.472,reach) - elbowBack
      aim.set(sign*(spread+.06*fold*(1-reach)),-Math.cos(armPitch),Math.sin(armPitch))
        .normalize().applyAxisAngle(axisX,shoulderCue.rotation.x*gesture)
        .applyAxisAngle(axisZ,shoulderCue.rotation.z*gesture)
      if (seated) {
        dir.copy(leg.upperDir).applyAxisAngle(axisX,shoulderCue.rotation.x*gesture)
          .applyAxisAngle(axisZ,shoulderCue.rotation.z*gesture)
        aim.lerp(dir,reach).normalize()
      }
      arm.delta.setFromUnitVectors(leg.upperDir,aim)
      arm.apply(chest.delta)
      shoulder.subVectors(arm.pos,chest.pos).applyQuaternion(chest.delta)
      if (midBack && spine) {
        shoulder.add(dir.subVectors(chest.pos,midBack.pos).applyQuaternion(midBack.delta))
          .add(dir.subVectors(midBack.pos,spine.pos).applyQuaternion(spine.delta)).add(spine.pos)
      } else shoulder.add(chest.pos)
      const elbowHeight = (shoulder.y + aim.y * leg.upperLength)*scale + rootY
      const incline = MathUtils.clamp(((seated ? .826 : .831)-elbowHeight)/(scale*leg.foreLength), seated ? -.19 : .025, .65)
      const rest = lerp(.18+.19*swing,motion[offset+1],weight)
      const bend = lerp(rest,Math.PI/2+incline+.18*(1-reach),fold)
      aim.set(sign*lerp(.04,-.32,reach),-Math.cos(bend),Math.sin(bend))
        .normalize().applyEuler(euler.set(elbowCue.rotation.x*gesture,elbowCue.rotation.y*gesture,0))
      elbow.delta.setFromUnitVectors(leg.lowerDir,aim)
      elbow.apply(arm.delta)
      if (seated) {
        // The compact hands already face the desk and have no finger chain.
        hand.delta.copy(elbow.delta).premultiply(twist.setFromAxisAngle(aim,
          sign === -1 ? -gestures.rightHand.rotation.z*gesture : 0))
        hand.apply(elbow.delta)
        continue
      }
      // Turn the palm down over the desk, easing back into a neutral hand on exit.
      aim.x -= sign*.10*reach
      aim.y -= .09*reach
      aim.normalize()
      hand.delta.setFromUnitVectors(leg.palmDir,aim).premultiply(
        twist.setFromAxisAngle(aim,sign*(1.35+1.55*fold)+(sign === -1 ? gestures.rightHand.rotation.z*gesture : 0)))
      hand.apply(elbow.delta)
    }
    return path
  }

  return { ...gestures, object, face, grip, pose, expression, soles: limbs.map(l=>l.sole) }
}
