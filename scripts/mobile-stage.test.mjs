import test from 'node:test'
import assert from 'node:assert/strict'
import { Group, PerspectiveCamera, Scene, Vector3 } from 'three'
import { seatPosition, shortestYaw, Turntable } from '../src/components/seminar/turntable.ts'

const world = node => node.getWorldPosition(new Vector3())
const close = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-7, actual + ' != ' + expected)

function room(count) {
  const scene = new Scene()
  const walls = new Group()
  const camera = new PerspectiveCamera()
  const table = new Group()
  const board = new Turntable(table)
  const port = new Group()
  port.position.set(.204, .784, .198)
  table.add(port)
  scene.add(walls, camera, board)
  camera.position.set(0, 2.27, 3.9)
  walls.position.set(-2, 1.6, -2.65)
  const anchors = [port]
  for (let i = 0; i < count; i++) {
    const seat = new Group()
    const { seatPos, baseRotY } = seatPosition(i, count)
    seat.position.copy(seatPos)
    seat.rotation.y = baseRotY
    board.seats.add(seat)
    for (const [y, z] of [[.47, -.04], [1.16, 0], [.8, .54]]) {
      const point = new Group()
      point.position.set(0, y, z)
      seat.add(point)
      anchors.push(point)
    }
  }
  scene.updateMatrixWorld(true)
  return { scene, board, walls, camera, anchors }
}

test('从 2 至 6 人任意切换，桌面、椅子、人物与桌上物件保持同一刚体变换', () => {
  for (let n = 2; n <= 6; n++) {
    const { scene, board, walls, camera, anchors } = room(n)
    const original = anchors.map(world)
    const roomMatrix = walls.matrixWorld.clone()
    const cameraMatrix = camera.matrixWorld.clone()
    const seats = board.seats.children
    for (const from of seats) {
      for (const to of seats) {
        if (from === to) continue
        board.align(from.position, 0, 0, true)
        const begin = board.rotation.y
        board.align(to.position, 0, 0, false)
        assert.ok(board.moving)
        for (let ms = 0; ms <= 900; ms += 30) {
          board.advance(ms)
          scene.updateMatrixWorld(true)
          assert.ok(camera.matrixWorld.equals(cameraMatrix))
          assert.ok(walls.matrixWorld.equals(roomMatrix))
          for (const [i, part] of anchors.entries()) {
            const expected = original[i].clone().applyAxisAngle(new Vector3(0, 1, 0), board.rotation.y)
            close(world(part).distanceTo(expected), 0)
          }
        }
        assert.equal(board.moving, false)
        assert.ok(Math.abs(board.rotation.y - begin) <= Math.PI + 1e-7)
        close(world(to).x, 0)
        close(world(to).z, -.975)
      }
    }
  }
})

test('首尾座位只转一格，同一发言人不重播，连续发言从当前角度接续', () => {
  const { board } = room(6)
  const seats = board.seats.children
  board.align(seats[5].position, 0, 0, true)
  const start = board.rotation.y
  board.align(seats[0].position, 0, 0, false)
  board.advance(530)
  close(Math.abs(board.rotation.y - start), Math.PI / 3)
  board.align(seats[0].position, 0, 531, false)
  assert.equal(board.moving, false)
  board.align(seats[1].position, 0, 532, false)
  board.advance(710)
  const mid = board.rotation.y
  board.align(seats[4].position, 0, 710, false)
  board.advance(710)
  close(mid, board.rotation.y)
  board.advance(1700)
  close(world(seats[4]).z, -.975)
})

test('手动环视后仍按当前观察方向对位，减少动态效果立即停稳', () => {
  const { board } = room(4)
  for (const azimuth of [-1.15, -.2, 0, .55, 1.15]) {
    for (const seat of board.seats.children) {
      board.align(seat.position, azimuth, 0, true)
      assert.equal(board.moving, false)
      const { x, z } = world(seat)
      close(shortestYaw(Math.atan2(x, z), azimuth + Math.PI), 0)
    }
  }
  board.align(undefined, 0, 0, false)
  board.advance(5, true)
  close(shortestYaw(board.rotation.y, 0), 0)
})
