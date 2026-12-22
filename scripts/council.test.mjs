import assert from 'node:assert/strict'
import { after, test } from 'node:test'
import { createServer } from 'vite'

const vite = await createServer({
  server: { middlewareMode: true, watch: null, hmr: false },
  define: { localStorage: 'undefined' },
  optimizeDeps: { noDiscovery: true },
})
after(() => vite.close())

const p = await vite.ssrLoadModule('/src/services/projects.ts')
const f = await vite.ssrLoadModule('/src/services/feedback.ts')
const { parseWeeklyHours } = await vite.ssrLoadModule('/src/services/weeklyBudget.ts')
const { availability, effectiveWeeklyHours, revisedProfile } = await vite.ssrLoadModule('/src/services/councilProfile.ts')
const { replayCases, getReplayExport, jumpReplayToFrame } = await vite.ssrLoadModule('/src/services/replay.ts')
const { evidenceLabel, excerptLabel } = await vite.ssrLoadModule('/src/services/evidenceLabels.ts')
const { readSnapshot } = await vite.ssrLoadModule('/src/domain/validateInterview.ts')
const { configSchema } = await vite.ssrLoadModule('/src/domain/interview.ts')
const { clampWeeklyHours, MAX_WEEKLY_HOURS } = await vite.ssrLoadModule('/src/services/live.ts')
const { buildInterviewMarkdown } = await vite.ssrLoadModule('/src/services/exportInterview.ts')

const ids = ['stu-default', 'teacher-research', 'teacher-engineering', 'teacher-postgrad', 'teacher-career']
const base = {
  major: '软件工程',
  grade: 2,
  weeklyHours: 8,
  maxTurns: 6,
  background: '独立做过课程项目，没有论文经验。',
  goal: '科研复现与工程实践如何取舍？',
  courses: ['数据结构'],
  constraints: ['周末有一整天可用，周中只有零散时间'],
}

const make = (update = {}, topology = 'supervisor', order = ids) => {
  const id = p.createLocalProject({ ...base, ...update }, order, undefined, undefined, topology)
  return p.getLocalSimulation(id)
}
const turns = (sim) => sim.snapshots.at(-1).turns
const teachers = (sim) => turns(sim).filter((t) => t.roleId !== ids[0])
const first = (sim) => teachers(sim).filter((t) => t.round === 1)
const roles = (list) => list.map((x) => x.roleId)
const sumMinutes = (actions) => actions.reduce((total, step) => total + (Number.parseInt(step, 10) || 0), 0)

test('weeklyBudget 与 councilProfile 在 paired.csv 全部 24 例及追问假设句上达到 100% 准确', () => {
  // All 24 paired.csv cases (baseline prior = 8 hours) + extra hypothetical check.
  const cases = [
    ['A01', '每周三小时', 3, 3],
    ['A02', '我每周可以投入 4 小时。', 4, 4],
    ['A03', '一周最多 2.5 小时', 2.5, 2.5],
    ['A04', '每周只有半小时', 0.5, 0.5],
    ['B01', '本周只剩两小时', 2, 2],
    ['B02', '我原来每周八小时，现在只有两小时，周末必须值班。', 2, 2],
    ['B03', '这周时间降到3小时。', 3, 3],
    ['B04', '周预算改为六小时。', 6, 6],
    ['C01', '如果每周只有一小时，能完成吗？', null, 8],
    ['C02', '假设我每周有 12 小时，可以做什么？', null, 8],
    ['C03', '假如这周只有两小时呢？', null, 8],
    ['C04', '如果只剩两小时怎么办？', null, 8],
    ['D01', '面试持续两小时。', null, 8],
    ['D02', '每周例会持续两小时。', null, 8],
    ['D03', '讲座安排在下周，时长三小时。', null, 8],
    ['D04', '每周通勤要花4小时。', null, 8],
    ['E01', '这周只剩两个晚上，各一小时。', 2, 2],
    ['E02', '这周只剩两个晚上，每晚一小时。', 2, 2],
    ['E03', '本周只剩两小时，如果周末休息怎么办？', 2, 2],
    ['E04', '本周只剩两小时。如果周末休息怎么办？', 2, 2],
    ['F01', '每周 0 小时。', 0, 0],
    ['F02', '每周 0.5 小时。', 0.5, 0.5],
    ['F03', '每周 40 小时。', 40, 40],
    ['F04', '每周 41 小时。', null, 8],
    ['EXTRA', '如果我每周只有两小时，怎么办？', null, 8],
  ]

  let passed = 0
  for (const [id, message, expectedRaw, expectedEffective] of cases) {
    assert.equal(parseWeeklyHours(message), expectedRaw, `${id} parseWeeklyHours mismatch: ${message}`)
    const { updated } = revisedProfile(base, message)
    assert.equal(effectiveWeeklyHours(updated), expectedEffective, `${id} revisedProfile mismatch: ${message}`)
    passed++
  }
  assert.equal(passed, 25)
})

test('action.mjs 四阶段动态演进：完成测试并报告干净目录复跑失败后推进计划，暂停与恢复不回退', () => {
  const stageIds = ['stu-default', 'teacher-research', 'teacher-engineering', 'teacher-postgrad']
  const config = {
    major: '软件工程',
    grade: 2,
    weeklyHours: 8,
    maxTurns: 6,
    goal: '科研复现与工程实践如何取舍？',
    courses: ['数据结构'],
    background: '做过一个课程项目，暂时没做过论文。',
    constraints: ['周末有一整天可用'],
  }
  const stages = [
    '现在每周只有两小时，周末必须值班。请重新安排。',
    '我已经完成代码测试，并留下失败和修复后的日志。在干净目录复跑仍然失败，我该先做什么？',
    '这周只有零小时。',
    '下次课前每周有3小时，请重新排期。',
  ]

  const id = p.createLocalProject(config, stageIds, undefined, undefined, 'supervisor')
  p.advanceLocalSimulation(id)

  const events = []
  for (const message of stages) {
    const prior = p.getLocalSnapshot(id).turns.map((t) => t.id)
    p.appendLocalFollowUp(id, message, { directive: 'weekly_plan' })
    p.completeLocalProject(id)
    const file = p.getLocalExport(id)
    const after = file.turns.slice(prior.length)
    const actions = file.result.reportSummary.keyActions
    events.push({
      message,
      prefixOK: JSON.stringify(file.turns.slice(0, prior.length).map((t) => t.id)) === JSON.stringify(prior),
      effective: file.result.effectiveConstraints,
      actions,
      minutes: sumMinutes(actions),
      changes: after.find((t) => t.roleId === stageIds[0])?.stateChanges ?? [],
      replies: after.filter((t) => t.roleId !== stageIds[0]).map((t) => [t.roleId, t.text]),
    })
  }

  // Stage 1: 8h -> 2h, weekend blocked -> 120m initial plan
  assert.equal(events[0].prefixOK, true)
  assert.equal(events[0].effective.weeklyHours, 2)
  assert.equal(events[0].minutes, 120)
  assert.ok(events[0].actions.some((a) => a.includes('补一个先失败再通过的测试')))

  // Stage 2: student reports completed tests + clean-dir rerun failure -> plan MUST advance!
  assert.equal(events[1].prefixOK, true)
  assert.equal(events[1].effective.weeklyHours, 2)
  assert.equal(events[1].minutes, 120)
  assert.notDeepEqual(events[1].actions, events[0].actions, '学生提交完成测试与失败日志后不得重复派发原任务')
  assert.ok(!events[1].actions.some((a) => a.includes('补一个先失败再通过的测试')), '已完成测试不得再次分派')
  assert.ok(events[1].actions.some((a) => /环境差异|依赖|报错/.test(a)), '应推进到干净目录环境差异排查')
  assert.ok(events[1].actions.some((a) => /最小复现脚本|重跑验证/.test(a)), '应推进到最小复现脚本与重跑验证')
  assert.ok(events[1].changes.some((c) => c.field === '已有成果'))
  assert.ok(events[1].changes.some((c) => c.field === '当前卡点'))
  assert.ok(!events[1].replies.some(([, text]) => text.includes('目前缺少实际结果')), '不得在学生已交日志后声称缺少实际结果')

  // Stage 3: 0h suspend -> [] / 0m
  assert.equal(events[2].prefixOK, true)
  assert.equal(events[2].effective.weeklyHours, 0)
  assert.deepEqual(events[2].actions, [])
  assert.equal(events[2].minutes, 0)

  // Stage 4: resume at 3h -> 180m AND preserves progressed stage (never reverts to already-completed test step)
  assert.equal(events[3].prefixOK, true)
  assert.equal(events[3].effective.weeklyHours, 3)
  assert.equal(events[3].minutes, 180)
  assert.ok(!events[3].actions.some((a) => a.includes('补一个先失败再通过的测试')), '恢复排期不得回退到已完成步骤')
  assert.ok(events[3].actions.some((a) => /环境差异|依赖|最小复现脚本/.test(a)))

  // Stage 5: student resolves clean-dir failure -> advances to documentation & peer verification (180m)
  p.appendLocalFollowUp(id, '干净目录复跑通过了，我已经把缺失依赖写进脚本，下一步做什么？')
  p.completeLocalProject(id)
  const stage5File = p.getLocalExport(id)
  const stage5Actions = stage5File.result.reportSummary.keyActions
  assert.equal(sumMinutes(stage5Actions), 180)
  assert.notDeepEqual(stage5Actions, events[3].actions, '解决卡点后应推进到文档固化与独立复核阶段')
  assert.ok(stage5Actions.some((a) => /文档|说明|独立试跑/.test(a)))
})

test('换座次保持议题优先，换目标或情绪调整发言人', () => {
  assert.deepEqual(roles(first(make())), roles(first(make({}, 'supervisor', [ids[0], ...ids.slice(1).reverse()]))))
  assert.equal(first(make({ goal: '只准备下周的前端实习面试，怎么讲课程项目？' }))[0].roleId, 'teacher-career')
  assert.equal(first(make({ goal: '我最近非常焦虑失眠，如何继续做科研？' }, 'supervisor', [...ids, 'T10_wellbeing']))[0].roleId, 'T10_wellbeing')
  assert.equal(teachers(make()).length, new Set(teachers(make()).map((t) => t.text)).size)
})

test('选人、并行独立答复、接棒与主持模式能改变执行', () => {
  const all = { goal: '科研、工程开发、保研与求职的取舍' }
  assert.equal(first(make(all, 'selector')).length, 1)
  const parallel = first(make(all, 'parallel_fanout'))
  assert.equal(parallel.length, 3)
  assert.ok(parallel.every((t) => t.replyToRoleId === ids[0]))
  const coordinated = first(make(all))
  assert.equal(coordinated[1].replyToRoleId, coordinated[0].roleId)
  assert.notDeepEqual(roles(teachers(make(all, 'swarm'))), roles(teachers(make(all))))
})

test('改预算后保留已确认原话，重新安排剩余发言、导出和结案', () => {
  const sim = make()
  p.advanceLocalSimulation(sim.id)
  const prefix = JSON.stringify(sim.snapshots[1].turns)
  const old = turns(sim).slice(2)
  p.appendLocalFollowUp(sim.id, '原来每周八小时，现在只有两小时，周末必须值班，请重新排期。', { directive: 'weekly_plan' })
  const snap = p.getLocalSnapshot(sim.id)
  assert.equal(snap.config.weeklyHours, 2)
  assert.equal(availability(snap.config), '仅工作日')
  assert.equal(JSON.stringify(snap.turns.slice(0, 2)), prefix)
  assert.equal(snap.turns[2].stateChanges[0].before, '8 小时')
  assert.ok(snap.turns[3].text.includes('120 分钟'))
  assert.ok(!turns(sim).slice(3).some((t) => /每周\s*8\s*小时|周末集中/.test(t.text)))
  assert.ok(turns(sim).slice(snap.turns.length).some((t, i) => t.text !== old[i]?.text))
  for (const s of sim.snapshots) readSnapshot(s, 'replay', sim.id)
  assert.equal(sumMinutes(sim.result.reportSummary.keyActions), 120)
  assert.ok(sim.result.recommendations.every((r) => Number(r.turnId.slice(1)) > 3))
  p.completeLocalProject(sim.id)
  const file = p.getLocalExport(sim.id)
  assert.equal(file.result.effectiveConstraints.weeklyHours, 2)
  assert.ok(file.evidence.every((e) => e.provenance === 'student' && !e.sourceUrl))
  const md = buildInterviewMarkdown({
    title: sim.title,
    mode: 'local',
    snapshot: p.getLocalSnapshot(sim.id),
    result: file.result,
    evidence: file.evidence,
  })
  assert.match(md, /本周行动（共用一个时间预算）/)
  assert.match(md, /学生自述/)
  p.appendLocalFollowUp(sim.id, '@周教授 有哪些验收标准？', { targetRoleId: 'teacher-research' })
  assert.equal(p.getLocalExport(sim.id).turns.at(-1).roleId, 'teacher-research')
})

test('换时段、截止日和已有成果能改变方案，假设与事件时长不覆盖周预算', () => {
  const blocked = make({ constraints: ['周六周日全天值班，完全不可用，只能在工作日投入。'] })
  assert.match(first(blocked)[0].text, /仅工作日/)
  assert.notEqual(first(blocked)[0].text, first(make())[0].text)
  assert.equal(revisedProfile(base, '如果每周只有两小时，周末值班怎么办？').changes.length, 0)
  assert.equal(revisedProfile(base, '面试持续两小时').updated.weeklyHours, 8)
  assert.equal(revisedProfile(base, '每周只能用三小时').updated.weeklyHours, 3)
  const r = revisedProfile(base, '下周面试，我已完成代码测试。')
  assert.ok(r.changes.some((c) => c.field === '最近节点'))
  assert.ok(r.changes.some((c) => c.field === '已有成果'))
})

test('三类追问每位教师有不同的检查标准，点名只答一次', () => {
  for (const directive of ['weekly_plan', 'risk_check', 'compare']) {
    const m = make()
    p.appendLocalFollowUp(m.id, '请结合我的条件补充。', { directive })
    const replies = p.getLocalSnapshot(m.id).turns.slice(2)
    assert.equal(replies.length, 2)
    assert.notEqual(replies[0].headline, replies[1].headline)
    assert.ok(!replies[1].text.endsWith(replies[0].text))
  }
})

test('示例资料标注为演示材料，不冒充官方检索原文', () => {
  for (const item of replayCases) {
    jumpReplayToFrame(item, item.snapshots.length - 1)
    const file = getReplayExport(item)
    assert.ok(file.evidence.every((e) => e.provenance === 'example'))
    assert.ok(file.result.recommendations.every((r) => r.kind !== 'fact'))
    assert.ok(file.evidence.filter((e) => e.status === 'available').every((e) => evidenceLabel(e) === '演示材料'))
    assert.ok(file.evidence.filter((e) => e.status === 'available').every((e) => excerptLabel(e).includes('演示摘要')))
  }
})

test('追问后只引用仍生效的条件，自动标题随时间变化，保留自定义标题', () => {
  const sim = make({ goal: '每周只有 8 小时，先科研还是工程？' })
  p.advanceLocalSimulation(sim.id)
  p.appendLocalFollowUp(sim.id, '现在只剩工作日两个晚上，各一小时。请排期。')
  const snap = p.getLocalSnapshot(sim.id)
  assert.equal(snap.config.weeklyHours, 2)
  assert.ok(snap.turns.at(-1).decision.evidenceIds.every((id) => id === 'profile-3'))
  assert.match(sim.title, /2 小时/)
  p.renameProject('local', sim.id, '自己的标题')
  p.appendLocalFollowUp(sim.id, '这周只有零小时。')
  assert.equal(sim.title, '自己的标题')
  assert.deepEqual([...sim.result.reportSummary.keyActions], [])
  assert.equal(sim.result.effectiveConstraints.weeklyHours, 0)
  p.appendLocalFollowUp(sim.id, '现在每周有3小时，请重新排期。')
  assert.equal(sim.result.effectiveConstraints.weeklyHours, 3)
  assert.equal(sumMinutes(sim.result.reportSummary.keyActions), 180)
})

test('删除项目级联清理项目条目、本地模拟及关联反馈，且不删除内置演示', () => {
  const sim = make({ goal: '删除级联清理验证' })
  const prefixedKey = `local:${sim.id}`
  const ratings = Object.fromEntries(f.FEEDBACK_DIMENSIONS.map((d) => [d.key, 4]))

  f.saveSessionFeedback({
    sessionKey: prefixedKey,
    mode: 'local',
    projectTitle: sim.title,
    ratings,
    tags: ['建议可直接落地'],
    comment: '带前缀键反馈',
  })
  f.saveSessionFeedback({
    sessionKey: sim.id,
    mode: 'local',
    projectTitle: sim.title,
    ratings,
    tags: [],
    comment: '裸 ID 键反馈',
  })

  assert.ok(p.findProject('local', sim.id))
  assert.ok(p.getLocalSimulation(sim.id))
  assert.ok(f.getSessionFeedback(prefixedKey))
  assert.ok(f.getSessionFeedback(sim.id))

  const deleted = p.deleteProject('local', sim.id)
  assert.equal(deleted, true)
  assert.equal(p.findProject('local', sim.id), undefined)
  assert.equal(p.getLocalSimulation(sim.id), undefined)
  assert.equal(f.getSessionFeedback(prefixedKey), undefined)
  assert.equal(f.getSessionFeedback(sim.id), undefined)

  // Builtin replay projects must remain protected from deletion.
  const builtinId = replayCases[0].snapshots[0].id
  assert.equal(p.deleteProject('replay', builtinId), false)
  assert.ok(p.findProject('replay', builtinId))
})

test('weeklyHours 边界在前后端契约与推荐限幅统一为 [0, 40]，本地回合诚实标注 local_rule', () => {
  assert.equal(MAX_WEEKLY_HOURS, 40)
  assert.equal(clampWeeklyHours(40), 40)
  assert.equal(clampWeeklyHours(41), 40)
  assert.equal(clampWeeklyHours(80), 40)
  assert.equal(clampWeeklyHours(0), 8)
  assert.equal(clampWeeklyHours(-5), 8)

  const ok = configSchema.safeParse({
    major: '软件工程',
    grade: 2,
    goal: '边界校验',
    weeklyHours: 40,
    maxTurns: 4,
  })
  assert.equal(ok.success, true)
  for (const badHours of [0, -1, 41, 80]) {
    const res = configSchema.safeParse({
      major: '软件工程',
      grade: 2,
      goal: '边界校验',
      weeklyHours: badHours,
      maxTurns: 4,
    })
    assert.equal(res.success, false, `weeklyHours=${badHours} 应被拒绝`)
  }

  const sim = make()
  const teacherTurns = teachers(sim)
  assert.ok(teacherTurns.length > 0)
  assert.ok(teacherTurns.every((t) => t.ruleFallback === true && t.generationSource === 'local_rule'))
})
