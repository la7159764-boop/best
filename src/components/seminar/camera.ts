interface Seat {
  x: number
  z: number
}

// A single room composition for all speakers. Keep the entire ring in view.
export function tableShot(aspect: number) {
  // A change in the height of the transcript or footer only alters the
  // vertical crop. Keep the camera, table size and horizon stable.
  const radius = 3.95
  const halfHeight = Math.max(1.13, 1.47 / Math.max(.32, aspect))
  const fov = 2 * Math.atan(halfHeight / radius) * 180 / Math.PI
  return { azimuth: 0, radius, y: 2.27, targetX: 0, targetY: .98, targetZ: 0, fov }
}

interface Point extends Seat { y: number }

// Interior clearances include the acoustic panels, glazing and suspended lights.
// Constrain the rendered view only so dragging back from a boundary stays smooth.
export function roomView(eye: Point, target: Point, seats: Iterable<{seatPos: Seat}>) {
  const dx = eye.x - target.x
  const dz = eye.z - target.z
  const requested = Math.hypot(dx, dz)
  if (requested < 1e-6) return { x: target.x, y: 1.4, z: target.z + 1, scale: 1 }
  const ux = dx / requested
  const uz = dz / requested
  const xLimit = Math.abs(ux) < 1e-6 ? Infinity : (Math.sign(ux)*4.55-target.x)/ux
  const zLimit = Math.abs(uz) < 1e-6 ? Infinity : uz > 0 ? (10.4-target.z)/uz : (-1.55-target.z)/uz
  let distance = Math.min(requested,xLimit,zLimit)
  // Keep close orbits out of chair backs and the seated participants.
  for (const {seatPos} of seats) {
    const x = seatPos.x - target.x
    const z = seatPos.z - target.z
    const across = x*uz-z*ux
    if (Math.abs(across) >= .58) continue
    const along = x*ux+z*uz
    const half = Math.sqrt(.58**2-across**2)
    if (Math.abs(distance-along) < half) distance = along+half
  }
  const scale = distance/requested
  return {
    x: target.x + ux*distance,
    y: Math.max(1.13, Math.min(2.58, target.y+(eye.y-target.y)*scale)),
    z: target.z + uz*distance,
    scale,
  }
}
