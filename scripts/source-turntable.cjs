// Standalone review reel. Only the camera moves. Keep the glTF rest pose and materials.
const {chromium}=require('playwright')
const {mkdirSync,writeFileSync}=require('node:fs')
const {spawn}=require('node:child_process')
const {once}=require('node:events')
const assert=require('node:assert/strict')
const roles=['student-f','student-m','teacher-f','teacher-m']
const out='artifacts/source'
const sample=process.argv.includes('--sample')
async function main(){
  const {createServer}=await import('vite')
  const server=await createServer({server:{host:'127.0.0.1',port:5218,hmr:false}})
  mkdirSync(out,{recursive:true})
  let browser,encoder
  try{
    await server.listen()
    browser=await chromium.launch({channel:process.env.OFFICE_BROWSER||'msedge'})
    const page=await browser.newPage()
    page.on('console',m=>{if(m.type()==='error')console.error(m.text())})
    await page.route('**/pr5-review.html',route=>route.fulfill({contentType:'text/html',body:'<link rel="icon" href="data:,">'}))
    await page.goto(server.resolvedUrls.local[0]+'pr5-review.html')
    await page.evaluate(async()=>{
      const T=await import('/node_modules/three/build/three.module.js')
      const {GLTFLoader}=await import('/node_modules/three/examples/jsm/loaders/GLTFLoader.js')
      const gl=new T.WebGLRenderer({antialias:true,alpha:true,preserveDrawingBuffer:true})
      gl.setSize(1080,1080)
      const scene=new T.Scene(), camera=new T.PerspectiveCamera(23,1,.05,12)
      scene.add(new T.HemisphereLight(0xfffaff,0xe3e7ee,1.48))
      function light(x,y,z,power,color){
        const l=new T.DirectionalLight(color,power)
        l.position.set(x,y,z)
        scene.add(l)
      }
      light(-3,5,4,1.65,0xfff5ea)
      light(4,2,3,.62,0xe4efff)
      light(2,4,-4,1.78,0xf4f9ff)
      const canvas=document.createElement('canvas')
      canvas.width=1920;canvas.height=1080
      const c=canvas.getContext('2d')
      const loader=new GLTFLoader()
      let actor,index
      window.loadActor=async(key,i)=>{
        if(actor){
          scene.remove(actor)
          actor.traverse(o=>{
            if(!o.isMesh)return
            o.geometry.dispose()
            o.skeleton?.dispose()
            for(const v of Object.values(o.material))if(v?.isTexture)v.dispose()
            o.material.dispose()
          })
        }
        actor=(await loader.loadAsync('/models/'+key+'.glb')).scene
        scene.add(actor)
        index=i
      }
      const panel=(x,width,angle,y,z,height,elevation)=>{
        gl.setSize(width,1080,false)
        camera.aspect=width/1080
        camera.updateProjectionMatrix()
        const r=height/(2*Math.tan(camera.fov*Math.PI/360))
        camera.position.set(r*Math.cos(elevation)*Math.sin(angle),y+r*Math.sin(elevation),z+r*Math.cos(elevation)*Math.cos(angle))
        camera.lookAt(0,y,z)
        gl.render(scene,camera)
        c.drawImage(gl.domElement,x,0)
      }
      window.drawFrame=t=>{
        const grad=c.createLinearGradient(0,0,0,1080)
        grad.addColorStop(0,'#efeeea');grad.addColorStop(1,'#d1d4d3')
        c.fillStyle=grad;c.fillRect(0,0,840,1080)
        c.fillStyle='#e2e5e5';c.fillRect(840,0,1080,1080)
        const shadow=c.createRadialGradient(420,962,1,420,962,250)
        shadow.addColorStop(0,'#39444840');shadow.addColorStop(1,'#39444800')
        c.save();c.translate(0,962);c.scale(1,.18);c.translate(0,-962)
        c.fillStyle=shadow;c.fillRect(0,700,840,520);c.restore()
        const a=t*2*Math.PI
        panel(0,840,a-Math.sin(a)*.46,.606,.14,1.62,.105)
        const sweep=Math.sin(a)
        panel(840,1080,sweep*.59,1.12-.055*sweep*sweep,[.055,.006,.005,.003][index],.405+.19*sweep*sweep,.025)
        c.fillStyle='#213e41'
        c.font='bold 31px Microsoft YaHei'
        c.fillText(['女学生','男学生','女导师','男导师'][index],52,67)
        c.font='19px Consolas'
        c.fillText('0'+(index+1)+' / 04     '+['student-f','student-m','teacher-f','teacher-m'][index]+'.glb',53,101)
        c.fillText('PR #5   /   fef3443   /   ORIGINAL PBR',53,1034)
        c.fillStyle='#245a5c';c.fillRect(0,1074,1920*(index+t)/4,6)
        return canvas.toDataURL('image/jpeg',.96).split(',')[1]
      }
    })
    if(!sample) encoder=spawn('ffmpeg',['-loglevel','error','-y','-f','image2pipe','-framerate','24','-vcodec','mjpeg','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','16','-preset','veryfast','-movflags','+faststart','-an','deliverables/campus/original-pr5.mp4'],{stdio:['pipe','inherit','inherit']})
    for(const [i,key] of roles.entries()){
      await page.evaluate(([key,i])=>window.loadActor(key,i),[key,i])
      for(let f=0;f<192;f+=sample?48:1){
        const b=Buffer.from(await page.evaluate(t=>window.drawFrame(t),f/191),'base64')
        if(f%48===0)writeFileSync(out+'/'+key+'-'+f+'.jpg',b)
        if(encoder&&!encoder.stdin.write(b))await once(encoder.stdin,'drain')
      }
      console.log(key)
    }
    if(encoder){
      encoder.stdin.end()
      assert.equal((await once(encoder,'close'))[0],0)
    }
  }finally{encoder?.stdin.end();await browser?.close();await server.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
