import assert from 'node:assert/strict'
import test from 'node:test'
import { Object3D } from 'three'
import { clips, perform, samplePose } from '../src/components/seminar/motion.ts'

function performer(phase = 0) {
  const parts = ['torso','head','neck','leftArm','rightArm','leftForearm','rightForearm','rightHand','pen','heldPen']
  return { ...Object.fromEntries(parts.map(name => [name,new Object3D()])), cue:'', since:0, phase, lookYaw:0 }
}

test('所有动作按时间顺序播放并回到坐姿', () => {
  for (const variants of Object.values(clips)) {
    for (const keys of variants) {
      assert.equal(keys[0][0],0)
      for (let i=1; i<keys.length; i++) assert.ok(keys[i][0]>keys[i-1][0])
      assert.ok(Object.values(samplePose(keys,keys.at(-1)[0])).every(v=>v===0))
    }
  }
})

test('听众错开动作，同一轮状态刷新不重播，新一轮重新触发', () => {
  const a = performer(), b = performer(1.45)
  const nod = (rig,turn,time) => perform(rig,'nodding','neutral',turn,.4,time,1/60,false)
  nod(a,'1',0)
  nod(b,'1',0)
  assert.notEqual(a.since,b.since)
  const start = a.since
  nod(a,'1',450)
  assert.equal(a.since,start)
  nod(a,'2',500)
  assert.ok(a.since>500)
})

test('写字时只有一支笔，打断或减少动态效果时收回', () => {
  const rig = performer()
  const write = (time,reduced=false) => perform(rig,'writing','focused','1',0,time,1/60,reduced)
  write(0)
  write(1050)
  assert.ok(rig.heldPen.visible && !rig.pen.visible)
  write(1060,true)
  assert.ok(!rig.heldPen.visible && rig.pen.visible)
  write(1080)
  perform(rig,'speaking','warm','2',0,1100,1/60,false)
  assert.ok(!rig.heldPen.visible && rig.pen.visible)
})
import { replyMood } from '../src/services/replyMood.ts'
import { replyClips } from '../src/components/seminar/motion.ts'

test('情绪映射优先保留担忧，不因有证据就自动庆祝', () => {
  assert.equal(replyMood({level:'negative'}, false, true), 'concerned')
  assert.equal(replyMood({level:'positive'}), 'inspired')
  assert.equal(replyMood({label:'温和鼓励'}), 'warm')
  assert.equal(replyMood({dominantDim:'好奇'}), 'curious')
  assert.equal(replyMood(null,false,true), 'focused')
  assert.equal(replyMood(null,true), 'curious')
  assert.equal(replyMood(), 'neutral')
})

test('六种回答有独立动作，长回答继续有节拍，减少动态时静止', () => {
  const poses = new Set()
  for (const [emotion, keys] of Object.entries(replyClips)) {
    const rig = performer()
    const frame = (t, reduced=false) => perform(rig,'speaking',emotion,'1',0,t,1/60,reduced)
    assert.ok(Object.values(samplePose(keys, keys.at(-1)[0])).every(v => v===0))
    for (let i=0;i<=48;i++) frame(i*1000/60)
    poses.add([rig.head.rotation.z,rig.leftForearm.rotation.x,rig.rightForearm.rotation.x].join('/'))
    frame(6400,true)
    assert.ok(rig.rightForearm.rotation.x===0)
    for(let i=0;i<=44;i++) frame(6400+i*1000/60)
    assert.ok(Math.abs(rig.rightForearm.rotation.x)>.01)
  }
  assert.equal(poses.size,6)
})

test('同轮改变情绪会接续新动作，相同情绪不重置计时', () => {
  const rig=performer()
  for(const [emotion,time] of [['warm',0],['concerned',400],['concerned',700]]){
    perform(rig,'speaking',emotion,'1',.1,time,1/60,false)
  }
  assert.equal(rig.since,400)
})
