import type { BufferGeometry } from 'three'
import { Vector3 } from 'three'

// Smooth only the shallow ridges around the eyelids and vermilion border.
// Work on the shared runtime template once. Exported glTF vertices often
// occupy the same point but have different normals and texture coordinates.
export function refineFaceSurface(geometry: BufferGeometry, reference: number[], glasses: boolean) {
  const pos = geometry.getAttribute('position')
  const normal = geometry.getAttribute('normal')
  const index = geometry.index
  if (!pos || !normal || !index || pos.count > 500_000) return
  const [x,mouth,eyes,depth] = reference
  const groups = new Map<string, number>()
  const ids = new Int32Array(pos.count).fill(-1)
  const points: Vector3[] = [], normals: Vector3[] = [], weights: number[] = []
  const links: Set<number>[] = []
  const temp = new Vector3()
  for (let i=0; i<pos.count; i++) {
    const py = pos.getY(i)
    if (py < mouth-.04 || py > eyes+.04 || pos.getZ(i)<depth) continue
    const dx = Math.abs(pos.getX(i)-x)
    const lid = Math.hypot((dx-.032)/.031,(py-eyes)/.023)
    const lip = Math.hypot(dx/.045,(py-mouth)/.026)
    const distance = glasses ? lip : Math.min(lid,lip)
    if (distance>1.32) continue
    const key = pos.getX(i)+','+py+','+pos.getZ(i)
    let k = groups.get(key)
    if (k===undefined) {
      k = points.length
      groups.set(key,k)
      points.push(new Vector3().fromBufferAttribute(pos,i))
      normals.push(new Vector3())
      links.push(new Set())
      const t = Math.min(1, Math.max(0, (1-distance)/.42))
      weights.push(t*t*(3-2*t))
    }
    ids[i]=k
    normals[k].add(temp.fromBufferAttribute(normal,i))
  }
  if (!points.length) return
  for (const n of normals) n.normalize()
  for (let i=0;i<index.count;i+=3) {
    const a=ids[index.getX(i)], b=ids[index.getX(i+1)], c=ids[index.getX(i+2)]
    if (a<0 || b<0 || c<0) continue
    links[a].add(b).add(c)
    links[b].add(c).add(a)
    links[c].add(a).add(b)
  }
  // Displace along the local normal only. Keep the silhouette and UV islands
  // together and cap the correction at 0.55 mm on both resolutions.
  const corrected = points.map((p,k)=>{
    if (!links[k].size) return p
    temp.setScalar(0)
    for (const j of links[k]) temp.add(points[j])
    const shift=temp.divideScalar(links[k].size).sub(p).dot(normals[k])
    return p.clone().addScaledVector(normals[k],weights[k]*Math.max(-.00055,Math.min(.00055,shift*.58)))
  })
  const shading = normals.map((n,k)=>{
    temp.setScalar(0)
    for (const j of links[k]) if(n.dot(normals[j])>.1) temp.add(normals[j])
    return n.clone().lerp(temp.normalize(),.52).normalize()
  })
  for (let i=0;i<ids.length;i++) {
    const k=ids[i]
    if(k<0 || !weights[k]) continue
    const p=corrected[k]
    pos.setXYZ(i,p.x,p.y,p.z)
    temp.fromBufferAttribute(normal,i).lerp(shading[k],weights[k]*.92).normalize()
    normal.setXYZ(i,temp.x,temp.y,temp.z)
  }
  normal.needsUpdate=pos.needsUpdate=true
}
