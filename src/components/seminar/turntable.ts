import { Group, MathUtils, Vector3 } from 'three'

// Local +Z points toward the default camera. Only roster changes can move
// individual seats. In a conversation, every seat keeps these coordinates.
export function seatPosition(index: number, total: number) {
  const angle = Math.PI + (index - (total - 1) / 2) * (2 * Math.PI / Math.max(2, total))
  const seatPos = new Vector3(Math.sin(angle) * .975, 0, Math.cos(angle) * .975)
  return { seatPos, baseRotY: Math.atan2(-seatPos.x, -seatPos.z) }
}

export function shortestYaw(from: number, to: number) {
  return Math.atan2(Math.sin(to - from), Math.cos(to - from))
}

export class Turntable extends Group {
  readonly seats = new Group()
  private start = 0
  private from = 0
  private target = 0
  private duration = 0

  constructor(table: Group) {
    super()
    this.name = 'Turntable'
    this.seats.name = 'Seats'
    table.name = 'Table'
    this.add(table, this.seats)
  }

  get moving() { return this.duration > 0 }

  // Put the speaker across the table, facing the viewer. Re-target from
  // the last displayed pose, including when another turn interrupts a spin.
  align(seat: Vector3 | undefined, azimuth: number, now: number, instant: boolean) {
    const goal = seat ? azimuth + Math.PI - Math.atan2(seat.x, seat.z) : 0
    if (!instant && Math.abs(shortestYaw(this.target, goal)) < .00001) return
    this.from = this.rotation.y
    const distance = shortestYaw(this.from, goal)
    this.target = this.from + distance
    this.start = now
    this.duration = instant || Math.abs(distance) < .00001 ? 0 : 350 + 165 * Math.abs(distance)
    if (!this.duration) this.rotation.y = this.target
  }

  advance(now: number, instant = false) {
    if (!this.duration) return
    const t = instant ? 1 : MathUtils.smootherstep(now - this.start, 0, this.duration)
    this.rotation.y = MathUtils.lerp(this.from, this.target, t)
    if (t >= 1) this.duration = 0
  }
}
