// Start a private Vite server. Render all six reactions on each actual rig.
const {chromium} = require('playwright')
const assert = require('node:assert/strict')
const {mkdirSync,writeFileSync} = require('node:fs')
const mobile=process.argv.includes('--mobile')
const out=mobile?'artifacts/campus-small':'artifacts/campus'
async function main(){
  const {createServer}=await import('vite')
  const server=await createServer({server:{host:'127.0.0.1',port:5204,hmr:false}})
  mkdirSync(out,{recursive:true})
  let browser
  try{
    await server.listen()
    browser=await chromium.launch({channel:process.env.OFFICE_BROWSER||'msedge'})
    const errors=[]
    const actors=['teacher-postgrad','teacher-research','stu-postgrad-intern','stu-research-eng']
    const movie=process.argv.includes('--movie')
    const masters=process.argv.includes('--masters')
    for(const actor of masters?actors.slice(0,1):actors){
      const page=await browser.newPage({viewport:{width:mobile?800:1024,height:720}})
      page.on('pageerror',e=>errors.push(e.message))
      page.on('console',m=>{if(m.type()==='error'||/Shader Error|GL_INVALID/.test(m.text()))errors.push(m.text())})
      const inputs=[]
      page.on('response',r=>{if(r.url().endsWith('.glb'))inputs.push(r.url())})
      await page.goto(server.resolvedUrls.local[0]+'scripts/emotion-preview.html')
      const ready=async()=>{
        await page.waitForSelector('body[data-ready=true] canvas.roundtable-canvas',{timeout:90000})
        await page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve()))))
        assert.deepEqual(errors,[])
      }
      await ready()
      const pick=async(id,value)=>{
        if(await page.inputValue(id)===value)return
        const before=await page.$('canvas.roundtable-canvas')
        await page.selectOption(id,value)
        await before.waitForElementState('hidden')
        await ready()
      }
      await pick('#actor',actor)
      await pick('#framing','portrait')
      await page.addStyleTag({content:'nav,#picker{opacity:0}'})
      const photo=name=>page.screenshot({path:out+'/'+name+'.jpg',quality:96})
      if(masters){
        for(const level of ['mobile','desktop']){
          await pick('#detail',level)
          assert.ok(inputs.some(s=>s.endsWith('masters/'+(level==='mobile'?'mobile/':'')+'teacher-f-100x.glb')))
          await photo(level+'-master')
        }
      }else{
        await photo(actor)
        await pick('#framing','')
        // Capture at fixed animation timestamps, independent of GPU speed.
        if(movie) await page.evaluate(async()=>{
          document.querySelector('nav button').click()
          await new Promise(resolve=>setTimeout(resolve,400))
          const raf=window.requestAnimationFrame.bind(window)
          let now=performance.now(), callback
          window.requestAnimationFrame=fn=>{
            if(fn.name!=='animate')return raf(fn)
            callback=fn
            return 0
          }
          await new Promise(resolve=>raf(()=>raf(resolve)))
          Object.defineProperty(performance,'now',{value:()=>now})
          window.frame=()=>{
            now+=1000/24
            callback(now)
            return document.querySelector('canvas.roundtable-canvas').toDataURL('image/jpeg',.94)
          }
        })
        const sequence=[[0,1],[2],[3,4],[5]]
        for(const i of movie?sequence[actors.indexOf(actor)]:[0,1,2,3,4,5]){
          await page.locator('nav button').nth(i).evaluate(b=>b.click())
          if(movie){
            await page.waitForTimeout(200)
            for(let j=0;j<56;j++){
              const jpeg=await page.evaluate(()=>window.frame())
              writeFileSync(out+'/frame'+String(i*56+j).padStart(3,'0')+'.jpg',Buffer.from(jpeg.split(',')[1],'base64'))
            }
            continue
          }
          await page.waitForTimeout(720)
          await ready()
          await photo(actor+'-'+i)
        }
      }
      console.log(actor,inputs.filter(s=>s.includes('teacher-')||s.includes('student-')).map(s=>new URL(s).pathname))
      await page.close()
    }
    assert.deepEqual(errors,[])
  }finally{
    await browser?.close()
    await server.close()
  }
}
main().catch(e=>{console.error(e);process.exitCode=1})
