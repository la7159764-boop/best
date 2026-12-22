import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

// Minimal localStorage shim for Node runtime before importing feedback.ts
const memoryStorage = new Map()
globalThis.localStorage = {
  get length() {
    return memoryStorage.size
  },
  key(index) {
    return Array.from(memoryStorage.keys())[index] ?? null
  },
  getItem(key) {
    return memoryStorage.has(key) ? memoryStorage.get(key) : null
  },
  setItem(key, value) {
    memoryStorage.set(String(key), String(value))
  },
  removeItem(key) {
    memoryStorage.delete(String(key))
  },
  clear() {
    memoryStorage.clear()
  },
}

const feedbackMod = await import('../src/services/feedback.ts')
const {
  buildDeidentifiedFeedbackReport,
  buildFeedbackReport,
  buildFeedbackReportJson,
  clearAllFeedback,
  createEmptyRatings,
  deleteSessionFeedback,
  getFeedbackSummaryStats,
  getSessionFeedback,
  getTurnReaction,
  isRatingsComplete,
  listAllFeedback,
  saveSessionFeedback,
  toggleTurnReaction,
} = feedbackMod

function readRepoFile(relPath) {
  return readFileSync(new URL(relPath, import.meta.url), 'utf8')
}

test('feedback.ts: 默认评分为未选 0 且未评全 5 项拒绝提交', () => {
  clearAllFeedback()
  const empty = createEmptyRatings()
  assert.deepEqual(empty, {
    personaAccuracy: 0,
    matchQuality: 0,
    contentDepth: 0,
    roleDistinctness: 0,
    evidenceTrust: 0,
  })
  assert.equal(isRatingsComplete(empty), false)

  assert.throws(
    () =>
      saveSessionFeedback({
        sessionKey: 'local:incomplete',
        mode: 'local',
        projectTitle: '未完成评分测试',
        ratings: { ...empty, personaAccuracy: 4, matchQuality: 3 },
        tags: [],
        comment: '',
      }),
    RangeError,
  )

  assert.throws(
    () =>
      saveSessionFeedback({
        sessionKey: 'local:out-of-range',
        mode: 'local',
        projectTitle: '越界评分测试',
        ratings: {
          personaAccuracy: 6,
          matchQuality: 4,
          contentDepth: 4,
          roleDistinctness: 4,
          evidenceTrust: 4,
        },
        tags: [],
        comment: '',
      }),
    RangeError,
  )

  assert.equal(getSessionFeedback('local:incomplete'), undefined)
  assert.equal(listAllFeedback().length, 0)
})

test('feedback.ts: 发言标注草稿不计入已评场次与均分，提交后保留标注', () => {
  clearAllFeedback()
  const reaction = toggleTurnReaction('local:proj-1', 'turn-a', 'helpful', {
    mode: 'local',
    projectTitle: '软工课设排期',
  })
  assert.deepEqual(reaction, { helpful: true, digDeeper: false })
  assert.deepEqual(getTurnReaction('local:proj-1', 'turn-a'), { helpful: true, digDeeper: false })

  const draft = getSessionFeedback('local:proj-1')
  assert.ok(draft)
  assert.equal(draft.submittedAt, '')
  assert.deepEqual(draft.ratings, createEmptyRatings())

  const statsBefore = getFeedbackSummaryStats()
  assert.equal(statsBefore.totalSubmissions, 0)
  assert.equal(statsBefore.overallAverage, 0)
  assert.equal(statsBefore.totalHelpfulTurns, 1)

  const saved = saveSessionFeedback({
    sessionKey: 'local:proj-1',
    mode: 'local',
    projectTitle: '软工课设排期',
    ratings: {
      personaAccuracy: 4,
      matchQuality: 5,
      contentDepth: 3,
      roleDistinctness: 4,
      evidenceTrust: 4,
    },
    tags: ['时间账算得清楚'],
    comment: '我是软工大二的张三，学号 20240001，想看更细任务拆解',
  })
  assert.ok(saved.submittedAt)
  assert.deepEqual(saved.helpfulTurnIds, ['turn-a'])

  const statsAfter = getFeedbackSummaryStats()
  assert.equal(statsAfter.totalSubmissions, 1)
  assert.equal(statsAfter.overallAverage, 4)
  assert.equal(statsAfter.averages.contentDepth, 3)
  assert.equal(listAllFeedback().length, 1)
})

test('feedback.ts: deleteSessionFeedback 精确删除单场并持久化，clearAllFeedback 清空全部', () => {
  clearAllFeedback()
  saveSessionFeedback({
    sessionKey: 'local:keep-me',
    mode: 'local',
    projectTitle: '保留场次',
    ratings: { personaAccuracy: 4, matchQuality: 4, contentDepth: 4, roleDistinctness: 4, evidenceTrust: 4 },
    tags: [],
    comment: '',
  })
  saveSessionFeedback({
    sessionKey: 'live:remove-me',
    mode: 'live',
    projectTitle: '待删场次',
    ratings: { personaAccuracy: 2, matchQuality: 3, contentDepth: 2, roleDistinctness: 3, evidenceTrust: 2 },
    tags: [],
    comment: '',
  })

  assert.equal(deleteSessionFeedback('live:non-existent'), false)
  assert.equal(deleteSessionFeedback('live:remove-me'), true)
  assert.equal(getSessionFeedback('live:remove-me'), undefined)
  assert.ok(getSessionFeedback('local:keep-me'))

  const persisted = JSON.parse(globalThis.localStorage.getItem('zhiwu:feedback:v1') || '{}')
  assert.equal('live:remove-me' in persisted, false)
  assert.equal('local:keep-me' in persisted, true)

  const removedCount = clearAllFeedback()
  assert.equal(removedCount, 1)
  assert.equal(listAllFeedback().length, 0)
})

test('feedback.ts: 去标识导出移除项目名、评语、sessionKey 与发言 ID，并兼容旧接口', () => {
  clearAllFeedback()
  toggleTurnReaction('live:secret-session-42', 'turn-99', 'dig_deeper', {
    mode: 'live',
    projectTitle: '张三的真实姓名与保研隐私项目',
  })
  saveSessionFeedback({
    sessionKey: 'live:secret-session-42',
    mode: 'live',
    projectTitle: '张三的真实姓名与保研隐私项目',
    ratings: { personaAccuracy: 5, matchQuality: 4, contentDepth: 4, roleDistinctness: 5, evidenceTrust: 3 },
    tags: ['证据溯源有说服力'],
    comment: '联系电话 13800138000，希望能补一份周末安排',
  })

  const deidentifiedRaw = buildDeidentifiedFeedbackReport('live:secret-session-42')
  const deidentified = JSON.parse(deidentifiedRaw)
  assert.equal(deidentified.scope, 'single-session')
  assert.equal(deidentified.deidentified, true)
  assert.ok(deidentified.consentNote.includes('不自动上传'))
  assert.equal(deidentified.entries.length, 1)

  const entry = deidentified.entries[0]
  assert.equal(entry.recordId, 'record-1')
  assert.equal(entry.digDeeperTurnCount, 1)
  assert.equal(entry.hasComment, true)
  assert.equal('sessionKey' in entry, false)
  assert.equal('projectTitle' in entry, false)
  assert.equal('comment' in entry, false)
  assert.equal('digDeeperTurnIds' in entry, false)
  assert.equal(deidentifiedRaw.includes('张三'), false)
  assert.equal(deidentifiedRaw.includes('13800138000'), false)
  assert.equal(deidentifiedRaw.includes('secret-session-42'), false)
  assert.equal(deidentifiedRaw.includes('turn-99'), false)

  // Backward-compatible buildFeedbackReport alias works
  const full = JSON.parse(buildFeedbackReport('live:secret-session-42'))
  assert.equal(full.deidentified, false)
  assert.equal(full.entries[0].projectTitle, '张三的真实姓名与保研隐私项目')
  const viaOptions = JSON.parse(buildFeedbackReportJson({ sessionKey: 'live:secret-session-42', deidentify: true }))
  assert.deepEqual(viaOptions.entries, deidentified.entries)
  assert.deepEqual(viaOptions.summary, deidentified.summary)
  assert.equal(viaOptions.deidentified, true)
  assert.equal(viaOptions.scope, 'single-session')
})

test('UI/CSS 守卫: FeedbackSurveyCard 无默认满分预填，具备删除与去标识控制', () => {
  const card = readRepoFile('../src/components/FeedbackSurveyCard.vue')
  assert.equal(/personaAccuracy:\s*5\b/.test(card), false, '不得默认预填 5 分')
  assert.ok(card.includes('createEmptyRatings'), '应使用 0 分初始值')
  assert.ok(card.includes(':disabled="!isComplete"'), '未完成 5 项评分时应禁用提交按钮')
  assert.ok(card.includes('请完成全部 5 项评分后提交'), '应提示完成全部 5 项评分')
  assert.ok(card.includes('deleteSessionFeedback'), '应支持删除单场反馈')
  assert.ok(card.includes('删除本场反馈'), '界面应提供删除本场反馈入口')
  assert.ok(card.includes('exportDeidentified = ref(true)'), '导出默认应开启去标识')
  assert.ok(card.includes('exportScopeAll = ref(false)'), '导出默认应限定当前场次')
  assert.equal(card.includes('内容深度'), false, 'FeedbackSurveyCard 不得残留与 feedback.ts 不一致的「内容深度」标签')
  assert.ok(card.includes('{{ dim.label }}'), 'FeedbackSurveyCard 应直接复用 FEEDBACK_DIMENSIONS.label')

  const exportedJson = JSON.parse(buildFeedbackReportJson({ deidentify: true }))
  assert.equal(exportedJson.dimensionLabels.contentDepth, '建议可执行度')
  assert.equal(exportedJson.dimensionLabels.evidenceTrust, '证据可信度')
})

test('实时会话冲突、时长上限及桌面与移动模型许可登记', () => {
  const liveSrc = readRepoFile('../src/services/live.ts')
  assert.equal(liveSrc.includes('Math.min(80'), false, 'live.ts 不得残留 weeklyHours 上限 80')
  assert.ok(liveSrc.includes('请确认后再暂停'), 'pauseLive 遇 409 应同步快照并抛出冲突提示')
  assert.ok(liveSrc.includes('请核对后再继续'), 'resumeLive 遇 409 应同步快照并抛出冲突提示')

  const licenseTxt = readRepoFile('../public/licenses/seminar-models.txt')
  for (const glb of ['white-person.glb', 'student-f.glb', 'student-m.glb', 'teacher-f.glb', 'teacher-m.glb', 'anatomy/mobile/']) {
    assert.ok(licenseTxt.includes(glb), `seminar-models.txt 缺少登记项: ${glb}`)
  }
})

test('UI/CSS 守卫: 320px/360px 案例按钮不竖向折行且标题不挤压按钮', () => {
  const personaCss = readRepoFile('../src/styles/setup-persona.css')
  const setupVue = readRepoFile('../src/features/setup/SetupPage.vue')
  const cases = setupVue.match(/<nav class="sp-cases-section"[\s\S]*?<\/nav>/)?.[0] ?? ''
  assert.ok(cases.includes('class="sp-case-card"'))
  assert.ok(cases.includes('class="sp-cases-title"'))
  assert.match(personaCss, /\.sp-cases-section\s*\{[^}]*grid-template-columns:\s*auto 1\.3fr 1fr 1fr/)
  assert.match(personaCss, /\.sp-case-card\s*\{[^}]*min-width:\s*0;[^}]*white-space:\s*nowrap/)
  assert.match(personaCss, /@media \(max-width: 359px\)[\s\S]*?\.sp-cases-section\s*\{[^}]*gap:\s*3px/)
  assert.match(personaCss, /\.sp-cases-section \.sp-case-card\s*\{[^}]*font-size:\s*12px/)
})

test('开场性能与 3D 生命周期守卫: 进入圆桌不阻塞于慢速 3D 资产且卸载彻底释放资源', () => {
  const intro = readRepoFile('../src/components/IntroExperience.vue')
  const stage = readRepoFile('../src/services/stageState.ts')
  const scene = readRepoFile('../src/components/RoundtableScene.vue')
  const persistent = readRepoFile('../src/components/PersistentRoundtable.vue')

  assert.equal(intro.includes(':disabled="!stageState.ready"'), false, '进入圆桌按钮不应被 3D 模型加载长期禁用')
  const capMatch = intro.match(/LOGO_FALLBACK_MS\s*=\s*(\d+)/)
  assert.ok(capMatch && Number(capMatch[1]) <= 2500, 'Logo 阶段应有 <= 2.5s 的兜底上限')
  assert.ok(persistent.includes('v-if="sceneActivated"'), '首屏 Logo 阶段应延迟挂载 Three.js 以避免双 WebGL 争抢')
  assert.ok(stage.includes('if (!stageState.ready)'), '3D 尚未就绪时点击进入圆桌不应隐藏 SetupPage')

  const readyIdx = scene.indexOf('stageState.ready = true')
  const loadModelIdx = scene.indexOf('await shellReady')
  assert.match(scene, /renderer\.render\(scene, renderCamera\)[^}]*stageState\.ready = true/)
  assert.ok(scene.lastIndexOf('requestAnimationFrame(animate)', loadModelIdx) > 0)
  assert.ok(readyIdx > 0 && loadModelIdx > 0 && readyIdx < loadModelIdx, 'stageState.ready 应在首帧渲染后立即就绪，不等待人物模型加载')
  assert.ok(scene.includes('webglcontextlost'), '应监听并降级处理 WebGL 上下文丢失')
  assert.ok(scene.includes('renderer.renderLists?.dispose()'), '卸载时应清理 renderer.renderLists')
  assert.ok(scene.includes('scene.clear()'), '卸载时应清理 scene 引用')
})
