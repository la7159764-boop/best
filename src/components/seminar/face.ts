import { Vector4, type MeshStandardMaterial, type Texture } from 'three'

// In rest-space metres on the four PBR actors: lip centre x/y, eye line,
// and the near edge of the cheek mask. Both resolutions use the same frame.
const landmarks: Record<string, [number, number, number, number]> = {
  'teacher-m': [.017, 1.688, 1.758, .055],
  'teacher-f': [.008, 1.691, 1.758, .082],
  'student-m': [.000, 1.668, 1.739, .046],
  'student-f': [.006, 1.681, 1.753, .090],
}

// Projected in metres from the compact seated meshes, before skinning.
export const seatedLandmarks: typeof landmarks = {
  'student-f': [.004,1.080,1.140,.054],
  'student-m': [.004,1.077,1.137,.012],
  'teacher-f': [.003,1.077,1.134,.009],
  'teacher-m': [-.003,1.092,1.151,.007],
}

// Linear response to a normalized surface sample around neutral (0.5).
// Retain the previous .08 slope as the reference, not a light multiplier.
const skinResponse = .08 * 10
const skinShader = `
  // Smooth 3D lattice in bind space avoids seams across the actor's UV islands.
  vec4 skinHash(vec4 n) {
    n = fract(n * .1031);
    n *= n + 33.33;
    return fract(n * (n + n));
  }
  float skinGrain(vec3 p) {
    vec3 cell = floor(p);
    vec3 f = fract(p);
    f = f*f*(3.-2.*f);
    float base = dot(cell,vec3(1.,157.,113.));
    vec4 corners = base + vec4(0.,1.,157.,158.);
    vec4 plane = mix(skinHash(corners),skinHash(corners+113.),f.z);
    vec2 row = mix(plane.xz,plane.yw,f.x);
    return mix(row.x,row.y,f.y)-.5;
  }
`

// The original viseme names come from feature/model. Its deltas are indexed
// against a different seated mesh, so use local falloff on the current mesh.
// x: aperture, y: width, z: rounding/projection, w: lid closure.
export function bindFace(material: MeshStandardMaterial, model: string, cloth: number[], textile?: Texture, seated = false) {
  const expression = new Vector4(0, 0, 0, 0)
  const reference = new Vector4(...(seated ? seatedLandmarks : landmarks)[model])
  material.onBeforeCompile = shader => {
    shader.uniforms.seatedRig = { value: seated }
    shader.uniforms.textile = {value:textile}
    shader.uniforms.clothTint = { value: cloth }
    shader.uniforms.darkSuit = { value: model === 'teacher-m' ? 1 : 0 }
    shader.uniforms.faceReference = { value: reference }
    shader.uniforms.articulation = { value: expression }
    const shared = 'uniform bool seatedRig; uniform vec4 faceReference; uniform vec4 articulation; varying float garment; varying vec3 lip; varying vec3 bindPoint;\n'
    shader.vertexShader = shared + shader.vertexShader.replace(
      '#include <begin_vertex>', `#include <begin_vertex>
      bindPoint = position;
      // Include skirts and trousers. Exclude shoes and the entire head.
      garment = seatedRig
        ? smoothstep(.125,.158,position.y)*(1.-smoothstep(.965,1.005,position.y))
        : smoothstep(.13,.17,position.y)*(1.-smoothstep(1.512,1.577,position.y));
      vec2 d = position.xy - faceReference.xy;
      float front = smoothstep(faceReference.w, faceReference.w+.022, position.z);
      lip = vec3(d,front);
      if (front > 0. && abs(d.x)<.085 && abs(d.y)<.12) {
        float x = d.x / .035;
        float contour = d.y - .003 * x*x;
        float soft = front * (1. - smoothstep(.021,.057,abs(d.x)));
        float lips = soft * (1. - smoothstep(.009,.028,abs(contour)));
        float jaw = soft * smoothstep(-.096,-.042,d.y) * (1. - smoothstep(-.007,.005,contour));
        // Move the lower lip with the jaw, while keeping the upper lip and nose stable.
        float lower = 1.-smoothstep(-.006,.003,contour);
        transformed.y -= articulation.x * (seatedRig ? .006*jaw + .0018*lips*lower : .010*jaw + .002*lips);
        transformed.x += articulation.y * lips * d.x * .24;
        transformed.y += max(0.,articulation.y) * lips * abs(d.x) * .062;
        transformed.z += .0048*articulation.z*lips - .003*articulation.x*jaw;
        float eyeY = position.y - faceReference.z;
        float lid = front*(1.-smoothstep(.008,.024,abs(abs(d.x)-(seatedRig ? .032 : .037))))
                    *(1.-smoothstep(.004,.016,abs(eyeY)));
        // The upper eyelid travels farther than the lower lid. Limit motion
        // at the corners to avoid folding nearby cheek or spectacle vertices.
        float closure = seatedRig ? mix(.26,.82,smoothstep(-.005,.004,eyeY)) : .77;
        transformed.y -= (eyeY+.001) * closure * articulation.w * lid;
      }`)
    shader.fragmentShader = shared + skinShader + 'uniform sampler2D textile; uniform vec3 clothTint; uniform float darkSuit;\n'
      + shader.fragmentShader.replace('#include <map_fragment>', `#include <map_fragment>
        vec3 rawSurface=diffuseColor.rgb;
        float luminance=dot(rawSurface,vec3(.213,.715,.072));
        float warm = smoothstep(.032,.12,rawSurface.r-rawSurface.b)
          *smoothstep(.07,.23,luminance);
        float headZone = smoothstep(-.095,-.055,lip.y);
        // Long dark hair can extend below the collar, behind the shoulders.
        float hair = headZone + (1.-headZone)*smoothstep(-.29,-.12,lip.y)
          *(1.-smoothstep(.014,.085,luminance))*(1.-smoothstep(.01,.07,bindPoint.z));
        float fabric=garment*(1.-warm)*(1.-hair);
        float skin=warm*(1.-hair*(1.-smoothstep(.10,.28,luminance)));
        // Keep suit lapels, skirt and trousers matte. Shirts use the jersey channel.
        float wool=1.-smoothstep(.07,.38,luminance);
        float tailoring = seatedRig ? max(wool,1.-smoothstep(.56,.64,bindPoint.y)) : wool;
        vec3 strands=texture2D(textile,vMapUv*mix(9.,13.,tailoring)).rgb;
        float thread=mix((strands.r-.685)*1.85,(strands.g-.462)*1.68,tailoring);
        diffuseColor.rgb*=1.+fabric*clamp(thread,-.24,.22);
        float mask = 1. - darkSuit * smoothstep(.025,.16,diffuseColor.r);
        mask *= 1. - smoothstep(.035,.10,diffuseColor.r - diffuseColor.b);
        diffuseColor.rgb *= mix(vec3(1.),clothTint,fabric * mask);
        // Keep eyelids, irises, mouth, clothing and non-skin pixels intact.
        vec2 eyeOffset = vec2(abs(lip.x)-(seatedRig ? .032 : .0367),bindPoint.y-faceReference.z);
        float eyeGuard = lip.z*(1.-smoothstep(.42,1.,length(eyeOffset/vec2(.023,.012))));
        float mouthGuard = lip.z*(1.-smoothstep(.48,1.,length(lip.xy/vec2(.030,.012))));
        // One tone response across the cheeks, eyelids and lip edges. Only
        // attenuate micro-detail over the lash line, iris and mouth seam.
        float feature = max(eyeGuard,mouthGuard);
        float faceSkin = headZone*smoothstep(.065,.29,luminance)
          *(1.-smoothstep(.057,.092,abs(lip.x)))*lip.z;
        float complexion = max(skin,faceSkin);
        float dermis = complexion*(1.-.84*feature);
        diffuseColor.rgb *= mix(vec3(1.),vec3(.84,.77,.73),
          complexion*headZone*smoothstep(.22,.71,luminance));
        if (seatedRig) {
          // Compress highlights on the imported eyelid rims without painting
          // over the original iris, glasses, lip pigment or eyebrows.
          float rimZone = lip.z*(1.-smoothstep(.5,1.3,length(eyeOffset/vec2(.023,.014))));
          diffuseColor.rgb *= 1.-.15*rimZone*smoothstep(.38,.78,luminance);
        }
        // Fade each octave before a pixel covers an entire feature. Derivatives
        // stay outside divergent branches, including the animated mouth below.
        float pixelSize = max(length(dFdx(bindPoint)),length(dFdy(bindPoint)));
        float broadFade = 1.-smoothstep(.003,.009,pixelSize);
        float poreFade = 1.-smoothstep(.00042,.00135,pixelSize);
        vec3 localSkin = bindPoint - vec3(faceReference.xy,faceReference.w);
        float tone = skinGrain(localSkin/.009);
        float pore = skinGrain(localSkin/.00135);
        float variation = tone*broadFade*.22 + pore*poreFade*.32;
        diffuseColor.rgb *= 1.+dermis*(tone*broadFade*vec3(.036,.062,.056)
                                     +pore*poreFade*.054);
        // Detail stays in bind space so eyelids and irises travel with the head.
        if (lip.z > .0 && abs(lip.x)<.073 && abs(lip.y)<.098) {
          // The seated actors have painted irises, lashes and glasses.
          if (!seatedRig) {
            vec2 q = vec2(abs(lip.x)-.0367,lip.y+faceReference.y-faceReference.z);
            q.y += .07*q.x;
            float lidShape = 1.-smoothstep(.58,1.,length(q/vec2(.017,.0069)));
            vec2 iris = vec2(q.x*sign(lip.x),q.y-.0005) / .0069;
            float r = length(iris);
            float ring = smoothstep(.25,.48,r)*(1.-smoothstep(.68,.97,r));
            float radial = sin(atan(iris.y,iris.x)*39.+r*7.);
            vec3 brown = vec3(.016,.007,.005) + vec3(.070,.032,.013)*ring*(1.0+.22*radial);
            float pupil = 1.-smoothstep(.32,.52,r);
            brown = mix(brown,vec3(.005,.003,.002),pupil);
            vec3 whiteEye = mix(diffuseColor.rgb,vec3(.72,.63,.55),.56);
            vec3 eyeColor = mix(whiteEye,brown,1.-smoothstep(.82,1.1,r));
            eyeColor *= .84-.25*iris.y;
            eyeColor += vec3(.88,.86,.80)*(1.-smoothstep(.08,.27,length(iris-vec2(-.29,.24))));
            float eyeWeight = lidShape * lip.z * (1.-smoothstep(.40,.97,articulation.w));
            diffuseColor.rgb = mix(diffuseColor.rgb,eyeColor,.88*eyeWeight);
          }
          // Lip seam and soft occlusion inside the open mouth.
          float edge = lip.x / .035;
          vec2 mouth = vec2(lip.x / (.021-.007*articulation.z),
                            (lip.y-.003*edge*edge) / max(.0001,.0030*articulation.x));
          float opening = (1.-smoothstep(.26,1.,dot(mouth,mouth))) * smoothstep(.06,.36,articulation.x);
          float cavity = smoothstep(-.6,.2,mouth.y);
          vec3 inner = mix(vec3(.15,.032,.028), vec3(.034,.005,.008), cavity);
          float teeth = smoothstep(.18,.48,mouth.y)*(1.-smoothstep(.64,.93,abs(mouth.x)));
          inner = mix(inner,vec3(.49,.365,.28),teeth*.59*(1.-articulation.z));
          diffuseColor.rgb = mix(diffuseColor.rgb,inner,opening*lip.z*.86);
        }`)
      .replace('#include <roughnessmap_fragment>',`#include <roughnessmap_fragment>
        roughnessFactor=mix(roughnessFactor,.72+.15*tailoring+.10*thread,fabric);

        // Slightly smoother forehead and nose, with bounded specular contrast.
        float centerZone = lip.z*(1.-smoothstep(.012,.033,abs(lip.x)))
          *smoothstep(.006,.04,lip.y);
        float skinRoughness = .52-.052*centerZone+clamp(${skinResponse}*variation,-.105,.105);
        roughnessFactor=mix(roughnessFactor,skinRoughness,complexion*(1.-.45*feature));`)
      .replace('#include <metalnessmap_fragment>',`#include <metalnessmap_fragment>
        metalnessFactor *= 1.-max(complexion,fabric);`)
      .replace('#include <normal_fragment_maps>',`#include <normal_fragment_maps>
        // Project bind-space height changes onto the deformed surface, after
        // the model's own normal map and before Three evaluates direct/IBL light.
        float soften = seatedRig ? complexion*feature*.46 : 0.;
        normal = normalize(mix(normal,nonPerturbedNormal,soften));
        vec3 sx = -dFdx(vViewPosition), sy = -dFdy(vViewPosition);
        vec3 rx = cross(sy,normal), ry = cross(normal,sx);
        float area = dot(sx,rx);
        vec2 slope = .00016*broadFade*vec2(dFdx(tone),dFdy(tone))
                   + .00008*poreFade*vec2(dFdx(pore),dFdy(pore));
        vec3 gradient = sign(area)*(slope.x*rx+slope.y*ry)/max(abs(area),1e-12);
        vec2 weave = vec2(dFdx(thread),dFdy(thread));
        vec3 fibre = sign(area)*.000065*(weave.x*rx+weave.y*ry)/max(abs(area),1e-12);
        normal = normalize(normal-dermis*gradient*min(1.,.085/max(length(gradient),1e-6))
          - fabric*fibre*min(1.,.07/max(length(fibre),1e-6)));`)
      .replace('#include <opaque_fragment>',`
        float rim=1.-clamp(dot(normal,normalize(vViewPosition)),0.,1.);
        outgoingLight+=fabric*rim*rim*(.021+diffuseColor.rgb*.19)*(.69+.31*wool);
        // A small warm wrap on shadowed skin approximates scattering on mobile.
        outgoingLight+=complexion*diffuseColor.rgb*vec3(.11,.042,.026)*(.18+rim);
        #include <opaque_fragment>`)
  }
  return expression
}
