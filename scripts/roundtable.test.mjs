import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { PerspectiveCamera, Vector3 } from 'three'
import { roomView, tableShot } from '../src/components/seminar/camera.ts'
import { speechParts } from '../src/domain/speech.ts'

test('气泡和记录按问题、讨论、结论展示，同类内容保留先后顺序', () => {
  assert.deepEqual(speechParts('建议先复现。每周只有两小时。可以拆开吗？时间有限。', false), [
    { kind: '问题', text: '可以拆开吗？' },
    { kind: '讨论', text: '每周只有两小时。\n时间有限。' },
    { kind: '结论', text: '建议先复现。' },
  ])
  assert.deepEqual(speechParts('时间有限。如何选？', true).map(part => part.kind), ['问题', '讨论'])
  assert.deepEqual(speechParts('建议先做实验。实验需要两小时。', false).map(part => part.kind), ['讨论', '结论'])
})

const left = { x: -.96, z: -.18 }
const middle = { x: 0, z: -.975 }
const right = { x: .96, z: -.18 }

for (const [name, aspect] of [['竖屏',366/398], ['横屏',404/170], ['桌面',854/794]]) {
  test(name + '固定机位能容纳旋转中的全部座位', () => {
    const view = tableShot(aspect)
    const camera = new PerspectiveCamera(view.fov, aspect, .04, 60)
    camera.position.set(0, view.y, view.radius)
    camera.lookAt(0, view.targetY, 0)
    camera.updateMatrixWorld()
    for (let az = 0; az < 2*Math.PI; az += .01) {
      for (const y of [.65, 1.38]) {
        const point = new Vector3(1.15*Math.sin(az), y, 1.15*Math.cos(az)).project(camera)
        assert.ok(Math.abs(point.x) < 1 && Math.abs(point.y) < 1, '旋转过程中身体或脸部被裁切')
      }
    }
  })
}

test('圆桌卡片沿用液态玻璃的背景和折射效果', () => {
  const css = readFileSync(new URL('../src/style.css',import.meta.url),'utf8')
  const filter = readFileSync(new URL('../src/components/GlassFilter.vue',import.meta.url),'utf8')
  assert.match(filter, /<feDisplacementMap[^>]+in2="edge"/, '需要按卡片边缘偏移背景')
  assert.doesNotMatch(css, /(?:^|[;{])\s*filter:\s*url\(#glass-distortion\)/m, '只能折射背景，不能扭曲文字')
  const shared = css.match(/\.speech-part,\s*\.liquid-glass,[^{}]*\.liquid-glass-pill\s*\{([^}]*)\}/)?.[1] ?? ''
  assert.match(shared, /backdrop-filter:[^;]*url\(#glass-distortion\)/, '卡片和标签应共用背景折射')
  assert.match(shared, /--glass-blur:\s*(?:[0-2](?:\.\d+)?|3)px;/, '避免整面高模糊遮住场景')
  for (const [,selectors,body] of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    if (!/\.(?:meeting-bottom-dock|role-inspector-drawer|setup-guided-sheet|mobile-bottom-nav|workspace-topbar)\b/.test(selectors)) continue
    if (!selectors.includes('.liquid-glass-') && !selectors.includes('::before')) continue
    if (selectors.includes('::before')) assert.doesNotMatch(body,/content:\s*none/,selectors)
    assert.doesNotMatch(body,/backdrop-filter:\s*none|background(?:-color)?:\s*(?:white|#fff\b|rgba\([^)]*,\s*0?\.[89]\d*\))/,selectors)
  }
})

test('角色状态和发言卡片按内容撑开，分类分块共用玻璃折射', () => {
  const css = readFileSync(new URL('../src/style.css', import.meta.url), 'utf8')
  assert.match(css, /\.role-drawer-scroll\s*\{[^}]*overflow-y:\s*auto/, '角色详情需要能滚动到最后一条发言')
  assert.match(css, /\.role-drawer-scroll\s*>\s*\*[^{}]*\{[^}]*flex-shrink:\s*0/, '状态卡和发言列表不能被压缩')
  assert.match(css, /\.progress-grid\s*\{[^}]*grid-auto-rows:\s*max-content[^}]*overflow-y:\s*auto/, '进度面板按内容撑开各行，允许滚动到最后一条结论')
  assert.match(css, /\.speech-part::before,[^{}]*\.liquid-glass::before,[^{}]*\{[^}]*mask-composite:\s*exclude/, '边缘高光不能盖住正文')
  assert.match(css, /\.speech-part\s*\{[^}]*color-mix\([^)]*var\(--part-bg\)[^)]*transparent/, '分类分块应保留半透明底色')
  for (const [, selectors, body] of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    if (/\.(role-turn-card|role-change-item|transcript-bubble|swimlane-card|recommendation-item)\s*$/.test(selectors)) {
      assert.doesNotMatch(body, /background(?:-color)?:/, '发言卡片应使用统一的玻璃背景')
    }
  }
})

test('手动旋转和缩放的极限位置始终留在墙面和吊灯内侧，避开椅背', () => {
  const seats = [left, middle, right].map(seatPos => ({seatPos}))
  for (const center of [{x: 0, z: 0}, left, middle, right]) {
    const target = {...center, y: 1}
    for (let angle = -1.15; angle <= 1.15; angle += .025) {
      for (const radius of [1.2, 1.6, 3, 6, 9, 12]) {
        for (const tilt of [.012, .39]) {
          const eye = { x: target.x + radius*Math.sin(angle), z: target.z + radius*Math.cos(angle),
            y: target.y + radius*Math.tan(tilt) }
          const view = roomView(eye, target, seats)
          assert.ok(Math.abs(view.x) <= 4.551 && view.z >= -1.551 && view.z <= 10.401)
          assert.ok(view.y >= 1.13 && view.y <= 2.58)
          assert.ok(view.scale > 0 && Number.isFinite(view.scale))
          for (const {seatPos} of seats) assert.ok(Math.hypot(view.x-seatPos.x,view.z-seatPos.z) >= .579)
        }
      }
    }
  }
})

test('访谈和准备页的下拉列表、追问及结果卡片共用玻璃样式', () => {
  const source = name => readFileSync(new URL('../src/'+name+'.vue',import.meta.url),'utf8')
  const interview = source('features/interview/InterviewPage')
  const setup = source('features/setup/SetupPage')
  assert.doesNotMatch(interview + setup, /<select[ >]/)
  if (interview.includes('followOpen')) {
    assert.match(interview, /class="follow-panel liquid-glass-sheet"/)
    assert.match(interview, /<SelectMenu id="follow-role"/)
  }
  assert.match(source('components/SelectMenu'), /class="select-options liquid-glass"/)
  assert.match(source('features/result/ResultPage'), /class="rec-editorial-card liquid-glass"/)
})

test('手机预设问题纵排、自动换行且不截断，输入区保留滚动并隐藏滚动条', () => {
  const css = readFileSync(new URL('../src/style.css', import.meta.url), 'utf8')
  assert.match(css, /\.suggested-questions\s*\{[^}]*flex-direction:\s*column/)
  assert.match(css, /\.suggested-question-pill\s*\{[^}]*white-space:\s*normal/)
  assert.match(css, /\.ppc-obsidian-input[^{}]*\{[^}]*scrollbar-width:\s*none/)
  for (const [,selectors,body] of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    if (selectors.includes('.suggested-question')) {
      assert.doesNotMatch(body, /line-clamp|flex-direction:\s*row|scroll-snap-type:\s*x/)
    }
  }
})

test('学生信息通过三个独立下拉标签选择，卡片和菜单共用液态玻璃', () => {
  const source = name => readFileSync(new URL('../src/'+name+'.vue', import.meta.url), 'utf8')
  const setup = source('features/setup/SetupPage')
  for (const id of ['student-major', 'student-grade', 'student-hours']) {
    assert.ok(setup.includes('<SelectMenu id="' + id + '"'), id + ' 应使用统一下拉列表')
  }
  assert.doesNotMatch(setup, /bg-popover|menuitemradio/, '标签菜单不应占用输入区高度')
  assert.match(source('components/SelectMenu'), /<Teleport to="body">/)
  assert.match(source('components/LiquidComposer'), /ppc-obsidian-card liquid-glass/)
  assert.match(source('components/TeacherPickerStrip'), /teacher-circular-overlay liquid-glass-sheet/)
  const projects = source('features/projects/ProjectsPage')
  assert.match(projects, /project-card liquid-glass/)
  assert.match(projects, /project-more-menu liquid-glass/)
})


test('圆桌开场等到舞台加载或降级后开放', () => {
  const scene = readFileSync(new URL('../src/components/RoundtableScene.vue', import.meta.url), 'utf8')
  assert.match(scene, /if \(!canCreateWebGLContext\(\)\) return showFallback\(\)/)
  assert.match(scene, /function showFallback\(\)[\s\S]*?stageState\.ready = true/)
  assert.match(scene, /await shellReady[\s\S]*?architecture\.mount\(shell\), oak\.ready[\s\S]*?castReady\.value = true\s+rebuildPeople\(\)/)
  assert.match(scene, /if \(!castReady\.value\) return\s+renderer\.render\(scene, renderCamera\)[\s\S]*?if \(!stageState\.ready && !disposed\) stageState\.ready = true/)
  const stage = readFileSync(new URL('../src/components/PersistentRoundtable.vue', import.meta.url), 'utf8')
  assert.match(stage, /v-if="!stageState\.ready" class="studio-loading"/)
})
