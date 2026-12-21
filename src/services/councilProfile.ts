import type { InterviewConfig, RoleSnapshot, Turn } from '../domain/interview'
import type { OrchestratorTopology } from '../domain/catalog'
import { getRoleTheme } from './roleTheme'
import { parseWeeklyHours } from './weeklyBudget'

const weekendOff = /(?:周末|周六(?:和|、)?周日|周六日|双休)[^，。；！？]{0,12}(?:值班|加班|没(?:有)?(?:空|时间)|不(?:能|可|行|安排)|无(?:空|法|时间)|上班|排满)|只(?:能|剩)(?:在)?(?:周中|工作日)|(?:避开|取消|不要安排在)周末/
const weekdayOff = /(?:工作日|周中)[^，。；！？]{0,8}(?:没空|不可用|上班没时间|无法安排)|只(?:能|有)(?:在)?周末/
const deadline = /(今天|今晚|明天|后天|本周|这周|下周|\d+天后|\d+月\d+日)[^。？！；，]{0,14}(面试|答辩|考试|交材料|截止|投递|笔试|提交|机试)/
const newPriority = /现在(?:只|改|先)|改为|改成|不再|优先|转向|只准备|先保|先做/
const pressure = /焦虑|失眠|崩溃|压力大|撑不住|内耗/
const completedSignal = /已经|已完成|完成了|做完了|做完|已有|做过|跑通了|通过了|写完了|补完了|留(?:下|存)了?[^，。；！？]{0,12}(?:日志|记录|测试)|拿到了/
const artifactSignal = /项目|简历|复现|代码|论文|实验|测试|日志|脚本|用例|材料|清单|对照|验证|基线/
const blockerSignal = /仍然失败|还是失败|依旧失败|复跑[^，。；！？]{0,8}失败|运行[^，。；！？]{0,8}失败|测试[^，。；！？]{0,8}失败|复现[^，。；！？]{0,8}失败|跑不通|报错|出错|卡在|卡住|无法运行|找不到依赖|依赖缺失|环境[^，。；！？]{0,8}失败|指标不符|结果不一致/
const resolvedSignal = /已解决|已修复|已经通过|复跑通过|复跑成功|验证通过|跑通了|全部通过/
const reproBlockerSignal = /干净目录|复跑|环境|依赖|命令|脚本|报错|失败|跑不通|复现/

export type ProgressStage = 'initial' | 'diagnose_repro' | 'blocker' | 'advance'

export function effectiveWeeklyHours(config: InterviewConfig): number {
  return config.constraints?.includes('暂无可用时间') ? 0 : config.weeklyHours
}

function stripHypotheticalClauses(raw: string): string {
  return raw
    .split(/[。；;！？!?\n]/)
    .map((part) => (part.split(/如果|假如|假设|倘若|要是/, 1)[0] ?? '').trim())
    .filter(Boolean)
    .join('；')
}

export function revisedProfile(config: InterviewConfig, rawMessage: string) {
  const updated = { ...config }
  const changes: Array<{ field: string; before: string; after: string }> = []
  const conditions = new Set(config.constraints ?? [])
  const change = (field: string, before: string, after: string) => {
    if (before !== after) changes.push({ field, before, after })
  }

  const oldTime = effectiveWeeklyHours(config)
  const oldAvail = availability(config)
  const wasUnavailable = Boolean(config.constraints?.includes('暂无可用时间'))

  // Use the unified weekly budget parser synced with backend weekly_budget.py.
  const parsedHours = parseWeeklyHours(rawMessage)
  if (parsedHours === 0) {
    conditions.add('暂无可用时间')
  } else if (parsedHours !== null && parsedHours > 0 && parsedHours <= 40) {
    conditions.delete('暂无可用时间')
    updated.weeklyHours = parsedHours
  }

  const newTime = conditions.has('暂无可用时间') ? 0 : updated.weeklyHours
  change('每周时间', oldTime + ' 小时', newTime + ' 小时')

  const message = stripHypotheticalClauses(rawMessage)
  const scheduleExplicitlyUpdated =
    weekendOff.test(message) ||
    weekdayOff.test(message) ||
    /周末(?:现在|恢复|又)?(?:可以|可用|有空|空出)/.test(message)

  if (conditions.has('暂无可用时间') && !wasUnavailable) {
    change('可用时段', oldAvail, '暂无可用时间')
  } else if (!conditions.has('暂无可用时间') && wasUnavailable && !scheduleExplicitlyUpdated) {
    const resumed = { ...updated, constraints: [...conditions] }
    change('可用时段', '暂无可用时间', availability(resumed))
  }

  if (scheduleExplicitlyUpdated) {
    for (const item of conditions) {
      if (/周末|工作日|周中|双休/.test(item)) conditions.delete(item)
    }
    if (weekendOff.test(message)) conditions.add('周末不可用')
    if (weekdayOff.test(message)) conditions.add('工作日不可用')
    if (!weekendOff.test(message) && !weekdayOff.test(message)) conditions.add('周末可用')
    updated.constraints = [...conditions]
    change('可用时段', wasUnavailable ? '暂无可用时间' : oldAvail, availability(updated))
  }

  const due = message.match(deadline)?.[0]
  if (due) {
    const was = [...conditions].find((x) => x.startsWith('最近节点：'))
    if (was) conditions.delete(was)
    conditions.add('最近节点：' + due)
    change('最近节点', was?.slice(5) ?? '未确认', due)
  }

  if (newPriority.test(message) && /科研|复现|面试|升学|考研|保研|就业|实习|开发|工程|论文/.test(message)) {
    const priority = message
      .split(/[，。；]/)
      .filter((x) => newPriority.test(x) && /科研|复现|面试|升学|考研|保研|就业|实习|开发|工程|论文/.test(x))
      .at(-1)
    if (priority && !/如果|假设|假如|倘若|要是/.test(priority)) {
      updated.goal = priority.trim()
      change('当前目标', config.goal, updated.goal)
    }
  }

  if (pressure.test(message) && !conditions.has('希望先减轻压力')) {
    conditions.add('希望先减轻压力')
    change('学习节奏', '常规', '先减负')
  }

  const sentences = message
    .split(/[。；]/)
    .map((s) => s.trim())
    .filter(Boolean)

  if (completedSignal.test(message) && artifactSignal.test(message)) {
    const outcomeSentence = sentences.find((s) => completedSignal.test(s) && artifactSignal.test(s))
      ?? sentences.find((s) => completedSignal.test(s))
    if (outcomeSentence) {
      const cleanOutcome = outcomeSentence
        .replace(/[，, ]*(?:我该先做什么|该先做什么|先做什么|下一步做什么|怎么办|请重新排期|请排期).*$/, '')
        .trim()
        .slice(0, 80)
      if (cleanOutcome) {
        const prevItem = [...conditions].find((x) => x.startsWith('已有成果：'))
        const nextItem = '已有成果：' + cleanOutcome
        if (prevItem !== nextItem) {
          change('已有成果', prevItem?.slice(5) ?? '待确认', cleanOutcome)
          if (prevItem) conditions.delete(prevItem)
          conditions.add(nextItem)
        }
      }
    }
  }

  const blockerSentence = sentences.find((s) => blockerSignal.test(s))
  const prevBlockerItem = [...conditions].find((x) => x.startsWith('当前卡点：'))
  if (blockerSentence) {
    const cleanBlocker = blockerSentence
      .replace(/[，, ]*(?:我该先做什么|该先做什么|先做什么|下一步做什么|怎么办|如何处理|怎么排查).*$/, '')
      .trim()
      .slice(0, 80)
    if (cleanBlocker) {
      const nextBlocker = '当前卡点：' + cleanBlocker
      if (prevBlockerItem !== nextBlocker) {
        change('当前卡点', prevBlockerItem?.slice(5) ?? '无', cleanBlocker)
        if (prevBlockerItem) conditions.delete(prevBlockerItem)
        conditions.add(nextBlocker)
      }
    }
  } else if (prevBlockerItem && resolvedSignal.test(message)) {
    conditions.delete(prevBlockerItem)
    change('当前卡点', prevBlockerItem.slice(5), '已解除')
  }

  if (oldTime !== newTime) {
    for (const item of conditions) if (/每周.{0,8}(小时|h)/i.test(item)) conditions.delete(item)
    updated.goal = updated.goal.replace(
      /每周(?:只有|仅|可用|有|可投入|大约)?\s*(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十]+|半)\s*(?:个)?(?:小时|h)/gi,
      '每周 ' + newTime + ' 小时',
    )
  }

  updated.constraints = [...conditions]
  return { updated, changes }
}

export function availability(config: InterviewConfig) {
  const explicit = (config.constraints ?? []).join('；')
  if (explicit.includes('暂无可用时间')) return '时段冲突，先确认'
  const text = /周末不可用|工作日不可用|周末可用/.test(explicit)
    ? explicit
    : [config.background, config.goal, explicit].join('；')
  if (weekendOff.test(text) && weekdayOff.test(text)) return '时段冲突，先确认'
  if (weekendOff.test(text)) return '仅工作日'
  if (weekdayOff.test(text)) return '仅周末'
  return /零散|碎片|每次|分散/.test(text) ? '分段完成' : '时段自选'
}

export const perspectives = {
  research: { label: '实验可信度', signal: /科研|论文|研究|实验|复现|实验室|课题|读博|进组|基线|消融/, artifact: '一张实验对照表' },
  engineering: { label: '可交付性', signal: /工程|开发|编程|代码|调试|测试|系统|项目|应用|前端|后端|作品|开源|干净目录|复跑|日志|依赖|报错/, artifact: '一个可运行的最小用例' },
  postgrad: { label: '升学窗口', signal: /考研|保研|升学|推免|夏令营|院校|绩点|专业课|排名|学分|研究生/, artifact: '一份带出处的节点表' },
  career: { label: '岗位验证', signal: /简历|投递|面试|实习|求职|秋招|春招|工作机会|就业|岗位|招聘/, artifact: '一份能追问的项目陈述' },
  wellbeing: { label: '可持续性', signal: pressure, artifact: '一条可承受的任务边界' },
}
export type Lens = keyof typeof perspectives

export function lensOf(role: RoleSnapshot): Lens {
  if (/wellbeing|身心|心态/.test(role.id + role.expertise)) return 'wellbeing'
  if (/career|interview/.test(role.id)) return 'career'
  if (/postgrad|recommendation|exam|positioning/.test(role.id)) return 'postgrad'
  if (/research|advisor|phd|^res$/.test(role.id)) return 'research'
  if (/engineering|^eng$/.test(role.id)) return 'engineering'
  return (Object.keys(perspectives) as Lens[]).find((key) => perspectives[key].signal.test(role.expertise)) ?? 'engineering'
}

export function contextOf(config: InterviewConfig) {
  const constraints = (config.constraints ?? []).join('；')
  const signal = [config.goal, constraints, config.background].join('；')
  const due = config.constraints?.find((c) => c.startsWith('最近节点：'))?.slice(5) ?? signal.match(deadline)?.[0]
  const work = config.constraints?.find((c) => c.startsWith('已有成果：'))?.slice(5)
  const blocker = config.constraints?.find((c) => c.startsWith('当前卡点：'))?.slice(5)
  const existing = work ?? (/(?:做过|有.{0,8}项目|项目经验)/.test(config.background ?? '') &&
    !/没有.{0,6}项目|没做过|无项目/.test(config.background ?? '') ? '已有课程项目' : undefined)
  const progressStage: ProgressStage = blocker
    ? (reproBlockerSignal.test(blocker) ? 'diagnose_repro' : 'blocker')
    : work
      ? 'advance'
      : 'initial'
  return {
    signal,
    due,
    work,
    blocker,
    progressStage,
    existing,
    availability: availability(config),
    distressed: pressure.test(signal) || signal.includes('希望先减轻压力'),
    subject: blocker || existing || config.courses?.[0] || config.major,
    deadline: due ? '临近' + due : config.grade >= 3 ? '临近升学或求职决策' : '先低成本试错',
  }
}

export function chooseSpeakers(
  config: InterviewConfig,
  teachers: RoleSnapshot[],
  turns: Turn[],
  prompt: string,
  topology: OrchestratorTopology,
  target?: string,
) {
  const ctx = contextOf(config)
  const last = turns.filter((t) => teachers.some((teacher) => teacher.id === t.roleId)).at(-1)
  // A handoff names a complementary check on the preceding contribution.
  const relay: Record<Lens, Lens> = {
    research: 'engineering',
    engineering: 'career',
    career: 'postgrad',
    postgrad: 'research',
    wellbeing: 'engineering',
  }
  const previousSpeaker = teachers.find((t) => t.id === last?.roleId)
  const handoff = topology === 'swarm' && previousSpeaker ? relay[lensOf(previousSpeaker)] : undefined
  const review = teachers
    .map((role) => {
      const key = lensOf(role)
      const lens = perspectives[key]
      const keyword = getRoleTheme(role.id, role.name, role.expertise).keywords.find((k) => k.length > 1 && prompt.includes(k))
      const urgent = key === 'wellbeing' && ctx.distressed && (pressure.test(prompt) || !turns.some((t) => t.roleId === role.id))
      const match = prompt.match(lens.signal)?.[0] ?? keyword
      const goal = config.goal.match(lens.signal)?.[0]
      const timing = ctx.due?.match(/面试|答辩|考试|交材料|截止|投递|笔试|提交|机试/)?.[0]
      const ownsDeadline = timing && (key === 'career'
        ? /面试|投递|笔试|机试/.test(timing)
        : key === 'postgrad'
          ? /交材料|考试|截止/.test(timing)
          : key === 'engineering' && /答辩|提交/.test(timing))
      const count = turns.filter((t) => t.roleId === role.id).length
      const reproLead = key === 'engineering' && ctx.progressStage === 'diagnose_repro' ? 6 : 0
      const fit =
        (match ? 10 : 0) +
        (goal ? 6 : 0) +
        (ownsDeadline ? 14 : 0) +
        (lens.signal.test(ctx.signal) ? 2 : 0) +
        (key === 'engineering' && (ctx.existing || effectiveWeeklyHours(config) <= 4) ? 3 : 0) +
        reproLead +
        (key === 'postgrad' && config.grade >= 3 && goal ? 2 : 0) +
        (urgent ? 40 : 0) +
        (role.id === target ? 100 : 0)
      const previous = last?.roleId === role.id
      const score = fit - Math.min(5, count) - (previous && topology === 'selector' ? 12 : 0) + (key === handoff && fit > 0 ? 8 : 0)
      const reason =
        role.id === target
          ? '学生点名'
          : urgent
            ? '压力信号优先'
            : ownsDeadline
              ? '近期节点涉及' + timing
              : reproLead > 0 && match
                ? '针对复跑失败排障'
                : key === handoff
                  ? '接续上一位导师，复查' + lens.label
                  : match
                    ? '追问涉及' + match
                    : goal
                      ? '目标涉及' + goal
                      : key === 'engineering' && ctx.existing
                        ? '可复用已有项目'
                        : '补充' + lens.label
      return { role, key, reason, fit, score, previous }
    })
    .sort((a, b) => b.score - a.score || a.role.id.localeCompare(b.role.id))
  const limit = target || topology === 'selector' ? 1 : topology === 'parallel_fanout' ? 3 : 2
  const candidates = review.filter((item, i) => i === 0 || (item.fit > 0 && item.key !== 'wellbeing' && item.score >= 0))
  const chosen = candidates.filter((item, i) => candidates.findIndex((other) => other.key === item.key) === i).slice(0, limit)
  if (topology === 'swarm' && chosen.length === 2 && chosen[0].previous && !ctx.distressed) chosen.reverse()
  const skipped = review
    .filter((r) => !chosen.includes(r))
    .map((r) => {
      const same = chosen.find((c) => c.key === r.key)
      const cause = target
        ? '本次为点名提问'
        : same
          ? '该判断由' + same.role.name.split('·')[0].trim() + '负责'
          : r.fit === 0
            ? '当前未涉及' + perspectives[r.key].label
            : '本轮先核验' + perspectives[chosen[0].key].label
      return r.role.name.split('·')[0].trim() + '（' + cause + '）'
    })
  return { chosen, skipped }
}
