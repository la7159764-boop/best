import { Euler, Group, MathUtils, MeshStandardMaterial, Quaternion, Sphere, SkinnedMesh, Vector3, Vector4, type Texture } from 'three'
import { joint, seatPath, solveKnee, strideFoot, turnOffset } from './seating'
import type { GestureControls } from './participant'

const {lerp,smootherstep,clamp}=MathUtils
const X=new Vector3(1,0,0), Y=new Vector3(0,1,0), Z=new Vector3(0,0,1)
const vertebrae=['L5','L4','L3','L2','L1',...Array.from({length:12},(_,i)=>'T'+(12-i)),
  'C7','C6','C5','C4','C3','C2','C1']

// Millimetres in the rigidly translated bind mesh: eye height, half pupil
// spacing, lip height, frontal depth. All maps follow the expression and rig.
const regions: Record<string, [number, number, number, number]> = {
  'student-f':[1527.68,32,1468.18,144], 'student-m':[1630.57,32,1572.27,156],
  'teacher-f':[1550.95,29.8,1494.95,154], 'teacher-m':[1664.42,31,1604.02,158],
}

function portraitSkin(mat: MeshStandardMaterial, role: string) {
  const tint = role === 'student-m' ? [.90,.89,.80] :
    role === 'teacher-m' ? [1.06,.99,.89] : [.99,.88,.75]
  mat.color.fromArray(tint)
  mat.roughness=1
  mat.onBeforeCompile=shader=>{
    shader.uniforms.zones={value:new Vector4(...regions[role])}
    shader.vertexShader='varying vec3 restMm;\n'+shader.vertexShader.replace(
      '#include <begin_vertex>', '#include <begin_vertex>\nrestMm=1000.*position;')
    shader.fragmentShader='varying vec3 restMm; uniform vec4 zones;\n'+shader.fragmentShader
      .replace('#include <map_fragment>',`#include <map_fragment>
        float frontal=smoothstep(zones.w-38.,zones.w-21.,restMm.z);
        vec2 orbit=vec2(abs(restMm.x)-zones.y,restMm.y-zones.x);
        float eyes=frontal*(1.-smoothstep(.45,.97,length(orbit/vec2(10.5,3.6))));
        float mouth=frontal*(1.-smoothstep(.52,1.12,length(
          vec2(restMm.x,restMm.y-zones.z-.0023*restMm.x*restMm.x)/vec2(26.,7.4))));
        float topHair=smoothstep(zones.x+46.,zones.x+64.,restMm.y);
        float backHair=smoothstep(zones.w-48.,zones.w-70.,restMm.z);
        float skinGeom=(1.-topHair)*(1.-backHair);
        float skinMask=smoothstep(.05,.24,dot(diffuseColor.rgb,vec3(.21,.72,.07)))*skinGeom*(1.-eyes);
        vec2 cheek=vec2(abs(restMm.x)-37.,orbit.y+23.)/vec2(20.,14.);
        float flushMask=exp(-dot(cheek,cheek))*frontal*skinMask;
        diffuseColor.rgb*=mix(vec3(1.),vec3(1.,.93,.90),skinMask);
        diffuseColor.rgb*=mix(vec3(1.),vec3(1.04,.83,.79),flushMask);
        diffuseColor.rgb*=mix(vec3(1.),vec3(1.06,.83,.82),mouth);
        vec2 iris=vec2(sign(restMm.x)*orbit.x,orbit.y);
        float pupil=(1.-smoothstep(2.0,4.85,length(iris)))*eyes;
        diffuseColor.rgb*=mix(vec3(1.),vec3(.42,.35,.32),pupil);
        float footprint=max(length(dFdx(restMm)),length(dFdy(restMm)));
        float glint=1.-smoothstep(.42,.96+.35*footprint,length(iris-vec2(1.18,1.35)));
        totalEmissiveRadiance+=vec3(.92,.88,.82)*eyes*glint*(1.-smoothstep(1.,3.,footprint));`)
      .replace('#include <roughnessmap_fragment>',`#include <roughnessmap_fragment>
        float hairFinish=clamp(.64+.20*roughnessFactor,.64,.82);
        float skinFinish=clamp(.34+.22*roughnessFactor,.36,.52);
        float finish=mix(hairFinish,skinFinish,skinMask);
        finish=mix(finish,.26,mouth);
        finish=mix(finish,.10,eyes);
        roughnessFactor=finish;`)
      .replace('#include <opaque_fragment>',`
        float rim=1.-clamp(dot(normal,normalize(vViewPosition)),0.,1.);
        outgoingLight+=skinMask*diffuseColor.rgb*vec3(.175,.068,.038)*(.26+rim*rim);
        #include <opaque_fragment>`)
  }
  mat.customProgramCacheKey=()=> 'portrait-pr5-rigid-v2'
}

function dress(mesh:SkinnedMesh, role:string, cloth:number[], textile?:Texture) {
  const mat=(mesh.material as MeshStandardMaterial).clone()
  mesh.material=mat
  mesh.userData.castInstance=true
  mesh.frustumCulled=false
  mesh.castShadow=mesh.receiveShadow=true
  mat.envMapIntensity=.58
  if (mat.name==='Hair'||mat.name==='Brows'||mat.name==='Lashes'){
    mat.alphaTest=.28
    mat.transparent=false
    mat.depthWrite=true
    mat.color.setRGB(.36,.31,.28)
  }
  if(mat.name==='Eyes'){
    mat.alphaTest=.1
    mat.transparent=false
    mat.roughness=.29
    mat.envMapIntensity=.94
    mesh.castShadow=false
  }
  if(mat.name==='PR5') portraitSkin(mat,role)
  if(mat.name==='Dermis'){
    mat.roughness=.46
    mat.color.multiplyScalar(.98)
    mat.onBeforeCompile=shader=>{
      shader.fragmentShader=shader.fragmentShader.replace('#include <opaque_fragment>',`
        float edge=1.-clamp(dot(normal,normalize(vViewPosition)),0.,1.);
        outgoingLight+=diffuseColor.rgb*vec3(.155,.062,.036)*(.26+edge*edge);
        #include <opaque_fragment>`)
    }
    mat.customProgramCacheKey=()=> 'dermis-v3'
  }
  if(mat.name==='Garment' && textile){
    mat.color.setRGB(...cloth.map(v=>clamp(.74+.26*v,.76,1.16)) as [number,number,number])
    mat.onBeforeCompile=shader=>{
      shader.uniforms.weave={value:textile}
      shader.fragmentShader='uniform sampler2D weave;\n'+shader.fragmentShader
        .replace('#include <map_fragment>',`#include <map_fragment>
          vec2 yarn=texture2D(weave, vMapUv*13.).rg;
          float wool=1.-smoothstep(.07,.43,diffuseColor.g);
          float fiber=mix(yarn.r-.685,yarn.g-.462,wool);
          diffuseColor.rgb*=1.+.39*fiber;`)
        .replace('#include <roughnessmap_fragment>',`#include <roughnessmap_fragment>
          roughnessFactor=clamp(.71+.15*wool+.13*fiber,.57,.95);`)
    }
    mat.customProgramCacheKey=()=> 'woven-v2'
  }
  return mat
}

export function anatomicalParticipant(object:Group, role:string, gestures:GestureControls, cloth:number[], textile?:Texture){
  const parts:SkinnedMesh[]=[]
  object.traverse(n=>{if(n instanceof SkinnedMesh)parts.push(n)})
  const mats=parts.map(m=>dress(m,role,cloth,textile))
  const skeleton=parts[0].skeleton
  // SkeletonUtils clones per mesh. All parts in one file share a skin.
  for (const part of parts) {
    part.skeleton=skeleton
    part.raycast=()=>{}
  }
  const read=(name:string)=>{
    const bone=skeleton.getBoneByName(name)??skeleton.getBoneByName(name.replace('.',''))
    if(!bone)throw Error('Missing anatomical landmark '+name)
    return joint(bone)
  }
  const spine=vertebrae.map(read), head=read('head')
  const sphere=new Sphere(), hit=new Vector3()
  const targets=[head,spine[17],spine[12],spine[6],spine[0]]
  parts[0].raycast=({ray,near,far},hits)=>{
    for(const target of targets){
      target.node.getWorldPosition(sphere.center)
      sphere.radius=target===head ? .145 : .195
      if(!ray.intersectSphere(sphere,hit))continue
      const distance=ray.origin.distanceTo(hit)
      if(distance>=near&&distance<=far)hits.push({distance,point:hit.clone(),object:parts[0]})
      return
    }
  }
  const footFloor=Math.min(...parts.map(p=>p.geometry.boundingBox?.min.y??0))
  const face=new Group(),grip=new Group(),expression=new Vector4()
  head.node.add(face)
  face.position.set(0,.124,0).applyQuaternion(head.node.getWorldQuaternion(new Quaternion()).invert())
  const limbs=['L','R'].map((side,i)=>{
    const at=(name:string)=>read(name+'.'+side)
    const thigh=at('upperleg01'),shin=at('lowerleg01'),foot=at('foot')
    const arm=at('upperarm01'),elbow=at('lowerarm01'),hand=at('wrist')
    const direction=(a:typeof arm,b:typeof arm)=>b.pos.clone().sub(a.pos).normalize()
    const palm=direction(hand,at('finger3-1'))
    if(i){
      hand.node.add(grip)
      grip.position.copy(palm).multiplyScalar(.09).applyQuaternion(hand.node.getWorldQuaternion(new Quaternion()).invert())
    }
    const fingers=Array.from({length:5},(_,f)=>Array.from({length:3},(_,j)=>at('finger'+(f+1)+'-'+(j+1))))
    const across=direction(fingers[1][0],fingers[4][0]).projectOnPlane(palm).normalize()
    return {s:i?-1:1,suffix:i?'_R':'_L',across,twist:at('lowerarm02'),thigh,shin,foot,arm,elbow,hand,palm,fingers,
      shoulder:at('shoulder01'),clavicle:at('clavicle'),eye:at('eye'),
      toes:Array.from({length:5},(_,i)=>at('toe'+(i+1)+'-1')),
      upper:i?gestures.rightArm:gestures.leftArm,lower:i?gestures.rightForearm:gestures.leftForearm,
      femur:thigh.pos.distanceTo(shin.pos),calf:shin.pos.distanceTo(foot.pos),
      forearm:elbow.pos.distanceTo(hand.pos),humerus:arm.pos.distanceTo(elbow.pos),
      upperDir:direction(arm,elbow),lowerDir:direction(elbow,hand),thighDir:direction(thigh,shin),
      calfDir:direction(shin,foot),target:new Vector3(),sole:new Vector3()}
  })
  const knee=new Vector3(),aim=new Vector3(),temp=new Vector3(),rot=new Quaternion(),e=new Euler()
  const lateral=new Vector3(), desired=new Vector3()
  const original=limbs[0].thigh.pos.y
  const shaped=parts.filter(m=>m.morphTargetInfluences).flatMap(m=>
    Object.entries(m.morphTargetDictionary??{}).map(([key,i])=>({key,i,values:m.morphTargetInfluences!})))
  const facial:Record<string,number>={}
  const chest=spine[16]
  function pose(progress:number,leaving=false){
    const path=seatPath(progress,leaving)
    const {yaw,lean,sit,tuck,walk,gesture,opacity}=path
    const step=Math.sin(walk*8*Math.PI)*(1-smootherstep(walk,.30,.49))
    object.rotation.y=yaw
    object.position.set(path.x,0,path.z)
    let y=lerp(-footFloor-.009*step*step,.542-original,sit)
    for(const l of limbs){
      const {s,target,sole,foot,thigh}=l
      strideFoot(progress,s,target,leaving)
      target.x+=s*(.106-.017*sit)
      target.z+=.023*sit+.202*tuck
      sole.copy(target)
      sole.z+=.055*Math.cos(yaw)
      sole.x+=.055*Math.sin(yaw)
      target.y+=foot.pos.y-footFloor+.003
      turnOffset(yaw,target.sub(object.position))
      y=Math.min(y,target.y+Math.sqrt(Math.max(0,(l.femur+l.calf-.001)**2-
        (target.x-thigh.pos.x)**2-(target.z-thigh.pos.z)**2))-thigh.pos.y)
    }
    object.position.y=y
    object.visible=opacity>.005
    for(const mat of mats){
      const fading=opacity<1
      if(fading!==mat.transparent){
        mat.transparent=fading
        mat.depthWrite=!fading
        mat.needsUpdate=true
      }
      mat.opacity=opacity
    }
    const pitch=lean+gestures.torso.rotation.x*gesture
    const turn=gestures.torso.rotation.y*gesture
    const gaze=gestures.head.rotation
    for(let i=0;i<spine.length;i++){
      const t=Math.min(1,(i+1)/17), u=Math.max(0,(i-16)/7)
      const b=spine[i]
      b.delta.setFromEuler(e.set(pitch*t-lean*.51*u,turn*t+gestures.neck.rotation.y*gesture*u,.017*step*t))
      b.apply(spine[i-1]?.delta)
    }
    const neck=spine[23]
    head.delta.copy(neck.delta).multiply(rot.setFromEuler(e.set(gaze.x*gesture-.23*lean,
      gaze.y*gesture-.32*Math.sin(yaw),gaze.z*gesture)))
    head.apply(neck.delta)
    const {x:open,y:spread,z:round,w:blink}=expression
    facial.Blink=blink
    facial.Open=open*.52
    facial.Smile=clamp(.13+spread*.60,0,.74)
    facial.Round=round*.62
    facial.Wide=Math.max(0,spread)*.38
    facial.Brow=.09+Math.min(.24,Math.abs(gaze.x))
    for(const l of limbs){
      const {s,thigh,shin,foot,arm,elbow,hand,upper,lower,clavicle,shoulder}=l
      l.eye.delta.copy(head.delta).multiply(rot.setFromAxisAngle(Y,gaze.y*gesture*.18))
      l.eye.apply(head.delta)
      l.target.y-=y
      solveKnee(thigh.pos,l.target,l.femur,l.calf,knee,temp)
      thigh.delta.setFromUnitVectors(l.thighDir,aim.subVectors(knee,thigh.pos).normalize())
      shin.delta.setFromUnitVectors(l.calfDir,aim.subVectors(l.target,knee).normalize())
      foot.delta.identity()
      thigh.apply()
      shin.apply(thigh.delta)
      foot.apply(shin.delta)
      for(const toe of l.toes){
        toe.delta.setFromAxisAngle(X,-.09*clamp(l.sole.y/.044,0,1))
        toe.apply(foot.delta)
      }
      const lag=s>0 ? .025 : -.021
      const fold=smootherstep(progress,.665+lag,.838+lag)
      const reach=smootherstep(progress,.798+lag,.974+lag)
      const lift=Math.max(0,-lower.rotation.x)*gesture
      clavicle.delta.copy(chest.delta).premultiply(rot.setFromAxisAngle(Z,s*lift*.09))
      clavicle.apply(chest.delta)
      shoulder.delta.copy(clavicle.delta).premultiply(rot.setFromAxisAngle(X,-.09*reach-.08*lift))
      shoulder.apply(clavicle.delta)
      const angle=lerp(path.motion[s>0?5:8]*path.weight+.23*step*s,.49,reach)
      aim.set(.19*s,-Math.cos(angle),Math.sin(angle)).normalize()
        .applyAxisAngle(X,upper.rotation.x*gesture).applyAxisAngle(Z,upper.rotation.z*gesture)
      arm.delta.setFromUnitVectors(l.upperDir,aim)
      arm.apply(shoulder.delta)
      const h=arm.pos.y+y+l.humerus*aim.y
      const incline=Math.asin(clamp((.838-h)/l.forearm,-.15,.72))
      const bend=lerp(.18+.15*step*s,Math.PI*.5+incline+.18*(1-reach),fold)
      aim.set(s*lerp(.055,-.37,reach),-Math.cos(bend),Math.sin(bend)).normalize()
        .applyEuler(e.set(lower.rotation.x*gesture,lower.rotation.y*gesture,0))
      elbow.delta.setFromUnitVectors(l.lowerDir,aim)
      elbow.apply(arm.delta)
      aim.x-=s*.09*reach
      aim.y-=.09*reach
      aim.normalize()
      // Align the index-to-pinky axis with the tabletop as the arm reaches.
      // Distribute pronation over the forearm instead of twisting the cuff.
      hand.delta.setFromUnitVectors(l.palm,aim)
      lateral.copy(l.across).applyQuaternion(hand.delta)
      desired.set(s*fold,0,fold-1).projectOnPlane(aim).normalize()
      const roll=Math.atan2(temp.crossVectors(lateral,desired).dot(aim),lateral.dot(desired))
        +(s<0?gestures.rightHand.rotation.z*gesture:0)
      hand.delta.premultiply(rot.setFromAxisAngle(aim,roll))
      l.twist.delta.copy(elbow.delta).slerp(hand.delta,.52)
      l.twist.apply(elbow.delta)
      hand.apply(l.twist.delta)
      const flex=clamp((bend-angle+lift)/2,0,1)
      facial['Shoulder'+l.suffix]=.12*reach+.19*lift
      facial['UpperArm'+l.suffix]=.28*flex
      facial['Forearm'+l.suffix]=.14*flex
      facial['Thigh'+l.suffix]=.14*path.weight
      facial['Calf'+l.suffix]=.14*clamp(l.sole.y/.044,0,1)
      lateral.copy(l.across).applyQuaternion(hand.delta).multiplyScalar(s)
      for(let f=0;f<5;f++){
        let parent=hand
        const curl=(f===0 ? .025 : .066+.015*f)*(1-.5*lift)
        for(const b of l.fingers[f]){
          b.delta.copy(parent.delta).premultiply(rot.setFromAxisAngle(lateral,curl))
          b.apply(parent.delta)
          parent=b
        }
      }
    }
    for(const m of shaped)m.values[m.i]=facial[m.key]??0
    return path
  }
  return {...gestures,object,face,grip,pose,expression,soles:limbs.map(l=>l.sole)}
}
