import * as THREE from 'three'
import { surface } from './surface'

function studioRug(map: THREE.Texture) {
  map.wrapS=map.wrapT=THREE.RepeatWrapping
  map.repeat.set(5,5)
  const mesh=new THREE.RingGeometry(0,1.82,96,42).rotateX(-Math.PI/2)
  const points=mesh.getAttribute('position')
  const colors=new Float32Array(points.count*3)
  for(let i=0;i<points.count;i++) {
    const r=Math.hypot(points.getX(i),points.getZ(i))
    const color=(.94-.53*Math.exp(-3*r*r))*(r>1.70?.82:1)
    colors.fill(color,i*3,i*3+3)
  }
  mesh.setAttribute('color',new THREE.BufferAttribute(colors,3))
  const textile=new THREE.MeshStandardMaterial({
    map,color:'#53787b',vertexColors:true,roughness:1,bumpMap:map,bumpScale:.0015,
  })
  textile.onBeforeCompile = shader=>{
    shader.fragmentShader=shader.fragmentShader.replace('#include <map_fragment>',`
      vec3 weave=texture2D(map,vMapUv).rgb;
      diffuseColor.rgb*=clamp(.40+1.46*weave.b,.55,1.45);`)
      .replace('#include <roughnessmap_fragment>',`
        float roughnessFactor=.69+.30*weave.g;`)
      .replace('#include <opaque_fragment>',`
        float fuzz=pow(1.-max(0.,dot(normal,normalize(vViewPosition))),3.);
        outgoingLight+=diffuseColor.rgb*fuzz*.55;
        #include <opaque_fragment>`)
  }
  return new THREE.Mesh(mesh,textile)
}

const base = import.meta.env.BASE_URL + 'office/'

// Real geometry handles occlusion and camera motion. Its UVs address the
// direct light, colour bleeding and shadows traced offline by Blender.
export function createSeminarRoom(scene: THREE.Scene, small: boolean, commitLighting: (dark: boolean) => void) {
  const room = new THREE.Group()
  room.name = 'ConsultationOffice'
  const loader = new THREE.TextureLoader()
  const facade = new THREE.MeshBasicMaterial({toneMapped:false})
  const interior = new THREE.MeshBasicMaterial({toneMapped:false, side:THREE.DoubleSide})
  const views = {value:null as THREE.Texture | null}
  const loaded = {value:0}
  let maps: THREE.Texture[] = []
  let generation = 0
  let darkMode: boolean | undefined
  let ready = Promise.resolve()
  let closed = false

  const campus = loader.loadAsync(base+'campus.webp').then(texture=>{
    if (closed) return texture.dispose()
    texture.colorSpace = THREE.SRGBColorSpace
    facade.map = texture
    facade.needsUpdate = true
  }).catch(error => console.warn('窗外背景加载失败',error))
  for (const side of [-1,0,1]) {
    const wing = new THREE.PlaneGeometry(42,21)
    if (side) {
      const uv = wing.attributes.uv
      for (let i=0;i<uv.count;i++) uv.setX(i,1-uv.getX(i))
    }
    wing.rotateY(-side*Math.PI/2).translate(side*21,1.2,side?-12:-33)
    room.add(new THREE.Mesh(wing,facade))
  }
  room.add(new THREE.Mesh(new THREE.PlaneGeometry(42,42).rotateX(-Math.PI/2).translate(0,-9.3,-12),
    new THREE.MeshBasicMaterial({color:'#938a80'})))
  // Window reflections come from the current Cycles environment. No refraction pass.
  const pane = new THREE.Mesh(new THREE.PlaneGeometry(2.04,2.09),
    new THREE.MeshStandardMaterial({color:'#cedfeb', roughness:.09, metalness:.74,
      transparent:true,opacity:.12,envMapIntensity:1.5,depthWrite:false}))
  pane.position.set(0,1.68,-2.652)
  pane.material.onBeforeCompile=shader=>{
    shader.fragmentShader=shader.fragmentShader.replace('#include <opaque_fragment>',`
      float angle=1.-clamp(dot(normal,normalize(vViewPosition)),0.,1.);
      diffuseColor.a+=.63*pow(angle,3.);
      #include <opaque_fragment>`)
  }
  room.add(pane)
  const rug = surface('rug.webp', '#80a76d')
  const carpet = studioRug(rug.texture)
  carpet.position.y = .001
  carpet.receiveShadow = true
  room.add(carpet)
  const border = new THREE.MeshStandardMaterial({color:'#c9b992',roughness:.87})
  for (const radius of [1.68, 1.714, 1.782]) {
    const band = new THREE.Mesh(new THREE.RingGeometry(radius, radius+.008, 96).rotateX(-Math.PI/2), border)
    band.position.y=.002
    room.add(band)
  }

  function setNight(dark:boolean) {
    if (closed || dark === darkMode) return
    darkMode = dark
    const ticket = ++generation
    const name = dark?'night':'day'
    const files = [name+(small?'-small':''),name+'-probe',name+'-views']
    ready = Promise.allSettled(files.map(file => loader.loadAsync(base + file + '.webp'))).then(results => {
      const next: THREE.Texture[] = []
      for (const result of results) if (result.status === 'fulfilled') next.push(result.value)
      const failed = results.find(result => result.status === 'rejected')
      if (failed) {
        next.forEach(t => t.dispose())
        throw failed.reason
      }
      if (closed || ticket!==generation) {
        next.forEach(t=>t.dispose())
        return
      }
      const [lightmap, probe, atlas] = next
      next.forEach(t=>{ t.colorSpace=THREE.SRGBColorSpace })
      lightmap.flipY=false
      lightmap.anisotropy=small?1:4
      probe.mapping=THREE.EquirectangularReflectionMapping
      atlas.generateMipmaps=false
      atlas.minFilter=THREE.LinearFilter
      interior.map=lightmap
      interior.needsUpdate=true
      scene.environment=probe
      scene.environmentRotation.y=Math.PI/2
      pane.material.opacity=dark ? .31 : .12
      facade.color.set(dark?'#30476d':'#e1edfa')
      views.value=atlas
      loaded.value=1
      maps.forEach(t=>t.dispose())
      maps=next
      commitLighting(dark)
    }).catch(error=>{
      if (!closed && ticket===generation) {
        darkMode=undefined
        console.warn('咨询室预渲染贴图加载失败',error)
      }
    })
  }

  async function mount(shell:THREE.Group) {
    let target: Promise<void>
    do {
      target = ready
      await Promise.all([target,campus,rug.ready])
    } while (!closed && target !== ready)
    if (closed) return
    if (!interior.map) throw new Error('未能读取咨询室光照贴图')
    shell.traverse(node=>{
      if (!(node instanceof THREE.Mesh)) return
      node.material.dispose()
      node.material=interior
    })
    room.add(shell)
  }

  // 16 equirectangular captures on the table perimeter. A fragment moving
  // with the table crosses between adjacent probe positions continuously.
  function reflectiveOak(material: THREE.MeshPhysicalMaterial) {
    material.onBeforeCompile = shader=>{
      shader.uniforms.officeViews=views
      shader.uniforms.hasOffice=loaded
      shader.vertexShader='varying vec3 officePoint;\n'+shader.vertexShader.replace(
        '#include <worldpos_vertex>','#include <worldpos_vertex>\n officePoint=(modelMatrix*vec4(transformed,1.)).xyz;')
      shader.fragmentShader=`
        varying vec3 officePoint;
        uniform sampler2D officeViews;
        uniform float hasOffice;
        vec3 ringSample(float id, vec2 uv) {
          float n=mod(id,16.);
          vec2 tile=vec2(mod(n,4.),3.-floor(n/4.));
          return texture2D(officeViews,(tile+clamp(uv,vec2(.003,.005),vec2(.997,.995)))*.25).rgb;
        }
      `+shader.fragmentShader.replace('#include <opaque_fragment>',`
        if (officePoint.y>.78 && hasOffice>.5) {
          vec3 ray=reflect(normalize(officePoint-cameraPosition),vec3(0.,1.,0.));
          vec2 uv=vec2(atan(ray.x,-ray.z)*.15915494+.5, asin(clamp(ray.y,-1.,1.))*.31830989+.5);
          float sector=atan(officePoint.z,officePoint.x+.00001)*2.54647909+16.;
          vec3 reflected=mix(ringSample(floor(sector),uv),ringSample(floor(sector)+1.,uv),fract(sector));
          float edge=smoothstep(.04,.7,length(officePoint.xz));
          outgoingLight=mix(outgoingLight,reflected,(.06+.22*edge)*pow(max(0.,1.-ray.y),1.65));
        }
        #include <opaque_fragment>`)
    }
  }

  function dispose() {
    if (closed) return
    closed = true
    scene.environment = null
    views.value = null
    loaded.value = 0
    interior.map = null
    maps.forEach(t => t.dispose())
    maps = []
    interior.dispose()
    facade.map?.dispose()
    facade.map = null
    facade.dispose()
  }
  return {room,setNight,mount,reflectiveOak,dispose}
}
