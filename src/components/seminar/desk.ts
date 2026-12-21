import { CanvasTexture, Color, Group, Mesh, MeshStandardMaterial, PlaneGeometry,
  RingGeometry, SRGBColorSpace, TorusGeometry, CylinderGeometry } from 'three'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'

function surface(w: number, h: number, draw: (ctx: CanvasRenderingContext2D) => void) {
  const c = document.createElement('canvas')
  c.width=512
  c.height=320
  draw(c.getContext('2d')!)
  const map=new CanvasTexture(c)
  map.colorSpace=SRGBColorSpace
  map.anisotropy=4
  return new Mesh(new PlaneGeometry(w,h),new MeshStandardMaterial({map,roughness:.76}))
}

export function notebookDetails(notebook: Mesh, accent: Color) {
  const page=surface(.263,.193,ctx=>{
    ctx.fillStyle='#fffbed'
    ctx.fillRect(0,0,512,320)
    ctx.fillStyle='#d0cfc2'
    for(let i=1;i<14;i++)ctx.fillRect(21,19+i*20,473,1.3)
    ctx.fillStyle='#c67767'
    ctx.fillRect(53,12,1.5,300)
    ctx.fillStyle='#334969'
    for(let i=0;i<5;i++){
      for(let j=0;j<4;j++)ctx.fillRect(67+j*83,48+i*20,28+27*Math.abs(Math.cos(i*11+j)),3)
    }
    ctx.fillStyle='#'+accent.getHexString()
    ctx.fillRect(66,22,144,8)
    for(let i=0;i<6;i++) {
      const h=19+10*i+13*Math.sin(i*7)
      ctx.fillRect(73+i*30,276-h,18,h)
    }
    ctx.fillStyle='#d4b9a4'
    ctx.fillRect(10,0,5,320)
  })
  page.rotation.x=-Math.PI/2
  page.position.set(.003,.0086,0)
  const wire=new MeshStandardMaterial({color:'#584e43',metalness:.69,roughness:.37})
  const loops=Array.from({length:11},(_,i)=>new TorusGeometry(.009,.0012,5,12).translate(-.129,.004,(i-5)*.016))
  const binding=new Mesh(mergeGeometries(loops),wire)
  notebook.add(page,binding)
  loops.forEach(g=>g.dispose())
}

export function laptopDetails(base: Mesh, lid: Mesh) {
  const keys=surface(.302,.204,ctx=>{
    ctx.fillStyle='#adb4ba';ctx.fillRect(0,0,512,320)
    ctx.fillStyle='#81898e';ctx.fillRect(162,210,188,97)
    ctx.fillStyle='#b4bcc6';ctx.fillRect(164,212,184,93)
    ctx.fillStyle='#232b36'
    for(let row=0; row<6; row++)for(let col=0;col<14;col++){
      if (row===5 && col>3 && col<10) continue
      ctx.fillRect(20+col*34,17+row*31,(row===5&&col===3)?234:29,26)
    }
  })
  keys.rotation.x=-Math.PI/2
  keys.position.y=.0056
  const screen=surface(.305,.196,ctx=>{
    ctx.fillStyle='#151d30';ctx.fillRect(0,0,512,320)
    ctx.fillStyle='#2e3d54';ctx.fillRect(10,15,492,32)
    ctx.fillStyle='#62d0be';ctx.fillRect(22,25,102,9)
    for(let i=0;i<13;i++){
      ctx.fillStyle=['#88bdf1','#b3d8c0','#ffcb8c'][i%3]
      ctx.fillRect(22+17*(i%3),64+i*18,65+70*Math.cos(i)**2,6)
    }
    ctx.strokeStyle='#66c8cd';ctx.lineWidth=4
    ctx.beginPath()
    for(let i=0;i<13;i++)ctx.lineTo(246+19*i,255-12*i+21*Math.sin(i*4))
    ctx.stroke()
  })
  screen.position.z=-.0047
  screen.rotation.y=Math.PI
  screen.material.emissive.set('#ffffff')
  screen.material.emissiveMap=screen.material.map
  screen.material.emissiveIntensity=.45
  base.add(keys)
  lid.add(screen)
}

export function addTableTrim(table: Group) {
  const walnut=new MeshStandardMaterial({color:'#614434',roughness:.45})
  const brass=new MeshStandardMaterial({color:'#cca263',metalness:.68,roughness:.33})
  const apron = new Mesh(new CylinderGeometry(.719,.708,.055,96),walnut)
  apron.position.y=.718
  apron.castShadow=true
  const bead=new Mesh(new TorusGeometry(.734,.0048,8,96).rotateX(Math.PI/2),brass)
  bead.position.y=.746
  const inlay=new Mesh(new RingGeometry(.708,.712,96).rotateX(-Math.PI/2),brass)
  inlay.position.y=.7833
  table.add(apron,bead,inlay)
}

export function waterDetails(cup: Mesh) {
  const glass=new MeshStandardMaterial({color:'#deeff3',transparent:true,opacity:.62,roughness:.21,metalness:.22})
  const rim = new Mesh(new TorusGeometry(.036,.00125,6,48).rotateX(Math.PI/2),glass)
  rim.position.y=.046
  const water=new Mesh(new CylinderGeometry(.033,.029,.056,48),
    new MeshStandardMaterial({color:'#84b0ba',transparent:true,opacity:.48,roughness:.17,depthWrite:false}))
  water.position.y=-.013
  const coaster = new Mesh(new CylinderGeometry(.049,.05,.004,24),
    new MeshStandardMaterial({color:'#866344',roughness:.89}))
  coaster.position.y=-.048
  cup.add(rim,water,coaster)
}
