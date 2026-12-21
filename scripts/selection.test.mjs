import { after, test } from 'node:test'
import assert from 'node:assert/strict'
import { createServer } from 'vite'
import { Vector4 } from 'three'

const vite = await createServer({
  server: {middlewareMode:true,hmr:false,watch:null},
  define:{localStorage:'undefined'},optimizeDeps:{noDiscovery:true},
})
after(()=>vite.close())
const {createArticulation,poseFace}=await vite.ssrLoadModule('/src/components/seminar/articulation.ts')
const {replayCases}=await vite.ssrLoadModule('/src/services/replay.ts')
const {replayHeadlines}=await vite.ssrLoadModule('/src/services/replayHeadlines.ts')
const utterance={key:'01',role:'res',text:'八一五鹅哦。',started:100,spoken:true,rate:1}

test('发言人独占口型，汉字按读音开合，标点及结束停顿',async()=>{
  const speech=createArticulation()
  await speech.setSpeech(utterance)
  assert.equal(speech.sample('eng',101),undefined)
  assert.equal(speech.sample('res',99),undefined)
  assert.equal(speech.sample('res',110).shape,'viseme_MBP')
  const shapes=['viseme_A','viseme_I','viseme_U','viseme_E','viseme_O']
  for (const [i,shape] of shapes.entries()){
    assert.equal(speech.sample('res',205+i*208).shape,shape)
  }
  assert.equal(speech.sample('res',1210),undefined)
  assert.equal(speech.sample('res',1480),undefined)
  await speech.setSpeech()
  assert.equal(speech.sample('res',200),undefined)
})

test('朗读按字边界校时，快速换人或停止后旧消息不再更新口型',async()=>{
  const speech=createArticulation()
  await speech.setSpeech(utterance)
  speech.boundary(4,300)
  assert.equal(speech.sample('res',315).shape,'viseme_O')
  speech.boundary(2,340)
  assert.equal(speech.sample('res',344).shape,'viseme_O')
  const pending=speech.setSpeech({...utterance,key:'02',role:'eng'})
  const next=speech.setSpeech({...utterance,key:'03',role:'stu',rate:1.5,text:'一八'})
  await Promise.all([pending,next])
  assert.equal(speech.sample('eng',200),undefined)
  assert.equal(speech.sample('stu',200).shape,'viseme_I')
  assert.equal(speech.sample('stu',245).shape,'viseme_MBP')
  const closing=speech.setSpeech({...utterance,key:'04'})
  await speech.setSpeech()
  await closing
  assert.equal(speech.sample('res',200),undefined)
})

test('眨眼错开，减少动态效果会立即停止表情，结束后自然闭口',()=>{
  const value = new Vector4(0,0,0,0)
  poseFace(value,{shape:'viseme_A',amount:1},'warm',0,78,.05,false)
  assert.ok(value.x>.4 && value.w>.9)
  poseFace(value,undefined,'neutral',1,78,.05,false)
  assert.equal(value.w,0)
  for(let i=0;i<10;i++)poseFace(value,undefined,'neutral',0,410+i*50,.05,false)
  assert.ok(value.x<.0001)
  poseFace(value,{shape:'viseme_A',amount:1},'warm',0,78,.05,true)
  assert.deepEqual(value.toArray(),[0,0,0,0])
})

test('三个回放每条发言都提供短字幕，首屏可读，时间分配可复算',()=>{
  const ids=new Set()
  for (const item of replayCases) {
    for (const snap of item.snapshots) for (const t of snap.turns) {
      assert.ok(t.headline && t.headline.length<=40,t.id)
      assert.equal(t.headline,replayHeadlines[t.id])
      ids.add(t.id)
      if(t.id==='t10'){
        assert.match(t.text,/共 7 小时，余下 1 小时机动/)
        assert.match(t.headline,/7 小时，留 1 小时/)
      }
    }
  }
  assert.equal(ids.size,29)
  assert.deepEqual(ids,new Set(Object.keys(replayHeadlines)))
})
