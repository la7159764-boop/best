import { computed, reactive, ref } from 'vue'
import type { Catalog, OrchestratorTopology } from '../domain/catalog'
import type {
  Evidence,
  InterviewConfig,
  RoleSnapshot,
  SessionResult,
  SessionSnapshot,
} from '../domain/interview'
import { readExport } from '../domain/validateInterview'
import { deleteSessionFeedback } from './feedback'
import { buildLocalSimulation, buildResultFromTurns } from './localCouncil'
import { defaultReplayCase, findReplayCase, replayCases, replayFrame, resetReplay } from './replay'
import { removeLiveRoleOverrides } from './roleDisplay'
import {
  deleteMyServerProject,
  fetchMyServerProjects,
  isServerAuthenticated,
  upsertMyServerProject,
  type ServerProjectRecord,
} from './serverMode'

export type ProjectMode = 'replay' | 'local' | 'live'

export interface SidebarProject {
  id: string
  mode: ProjectMode
  title: string
  pinned: boolean
  updatedAt: number
  builtin?: boolean
  config?: InterviewConfig
  liveStatus?: SessionSnapshot['status']
  liveTurns?: number
  liveMaxTurns?: number
  liveRoles?: RoleSnapshot[]
}

export interface LocalFollowUpOptions {
  targetRoleId?: string
  directive?: string
}

export interface LocalSimulation {
  topology?: OrchestratorTopology
  id: string
  title: string
  snapshots: SessionSnapshot[]
  frame: number
  result: SessionResult
  evidence: Evidence[]
}

export interface ProjectDeleteOutcome {
  deleted: boolean
  remoteSynced: boolean
  error?: string
}

const PROJECTS_KEY = 'zhiwu:projects:v1'
const LOCALS_KEY = 'zhiwu:local-sims:v1'
const PENDING_DELETES_KEY = 'zhiwu:pending-server-deletes:v1'
const TOPOLOGY_KEY = 'zhiwu:session-topology:v1'
const THINKING_SESSION_PREFIX = 'zhiwu:session-thinking:'

export const defaultLocalCatalog: Catalog = {
  presets: [
    {
      id: 'preset-research-eng',
      title: '科研入门还是工程实践',
      config: {
        major: '软件工程',
        grade: 2,
        goal: '每周可用时间有限，比较科研入门和工程实践该怎么选，同时守住专业课绩点',
        weeklyHours: 8,
        maxTurns: 4,
        courses: ['数据结构', '操作系统', '计算机网络'],
        background: '课内绩点排名前 22%，做过课内全栈项目但尚未读过顶会论文，缺公开开源履历。',
        constraints: ['周中仅 45–60 分钟零散时段', '仅周末有半天整块专注时间'],
      },
      roleIds: ['stu-default', 'teacher-research', 'teacher-engineering', 'teacher-postgrad'],
    },
    {
      id: 'preset-grad-intern',
      title: '准备保研还是先找实习',
      config: {
        major: '计算机科学与技术',
        grade: 3,
        goal: '大三上学期在保研夏令营和暑期大厂实习之间做取舍，避免双线踏空',
        weeklyHours: 12,
        maxTurns: 4,
        courses: ['算法设计', '机器学习', '数据库系统'],
        background: '绩点排名前 12%，有院级竞赛经历但缺少一作论文，夏令营与暑期实习面试撞期。',
        constraints: ['4–6 月时间窗口高度重叠', '需兼顾大三下专业限选课结课'],
      },
      roleIds: ['stu-default', 'teacher-postgrad', 'teacher-career', 'teacher-research'],
    },
    {
      id: 'preset-cross-major',
      title: '跨方向切入大模型应用',
      config: {
        major: '信息管理与信息系统',
        grade: 2,
        goal: '非计算机专业如何利用课余时间建立 AI 工程与研究基础，做出非套壳作品',
        weeklyHours: 10,
        maxTurns: 4,
        courses: ['Python 程序设计', '概率统计', '数据挖掘'],
        background: '具备基础 Python 与业务分析能力，但缺少数据结构与系统工程背景，容易信息焦虑。',
        constraints: ['非科班先修薄弱', '希望避免刷网课拖延与半途而废'],
      },
      roleIds: ['stu-default', 'teacher-engineering', 'teacher-research', 'teacher-career'],
    },
  ],
  roles: [
    {
      id: 'stu-default',
      type: 'student',
      name: '林同学',
      expertise: '本科在读',
      knowledgeBoundary: '本人已修课程、时间安排与真实困惑',
    },
    {
      id: 'teacher-research',
      type: 'teacher',
      name: '周教授 · 科研训练',
      expertise: '科研入门',
      knowledgeBoundary: '论文精读、基线复现与实验室入门要求',
    },
    {
      id: 'teacher-engineering',
      type: 'teacher',
      name: '陈老师 · 工程实践',
      expertise: '工程实践',
      knowledgeBoundary: '软件工程项目拆分、代码规范与可交付作品',
    },
    {
      id: 'teacher-postgrad',
      type: 'teacher',
      name: '李老师 · 升学规划',
      expertise: '升学保研',
      knowledgeBoundary: '保研时间线、夏令营材料与科研竞赛加分项',
    },
    {
      id: 'teacher-career',
      type: 'teacher',
      name: '王导师 · 实习求职',
      expertise: '实习求职',
      knowledgeBoundary: '技术面试准备、实习时间窗口与简历项目打磨',
    },
    {
      id: 'T10_wellbeing',
      type: 'teacher',
      name: '许老师 · 学业节律',
      expertise: '压力调节与学习节奏',
      knowledgeBoundary: '帮助安排可承受的学习任务，不作临床判断。',
    },
  ],
  fields: {
    major: { required: true, minLength: 1, maxLength: 40 },
    grade: { required: true, min: 1, max: 5 },
    goal: { required: true, minLength: 2, maxLength: 200 },
    weeklyHours: { required: true, min: 1, max: 40 },
    maxTurns: { required: true, min: 2, max: 8 },
    courses: { required: false },
    background: { required: false },
    constraints: { required: false },
  },
}

const builtinReplayProjects: SidebarProject[] = replayCases.map((replayCase, index) => ({
  id: replayCase.snapshots[0].id,
  mode: 'replay',
  title: replayCase.title,
  pinned: false,
  updatedAt: Date.now() - index * 1000,
  builtin: true,
  config: replayCase.snapshots[0].config,
}))

function loadJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key)
    return raw ? (JSON.parse(raw) as T) : fallback
  } catch {
    return fallback
  }
}

function saveJson(key: string, value: unknown) {
  try {
    localStorage.setItem(key, JSON.stringify(value))
  } catch {
    // Ignore storage quota errors in restricted environments
  }
}

const state = reactive({
  projects: loadJson<SidebarProject[]>(PROJECTS_KEY, [...builtinReplayProjects]),
  locals: loadJson<Record<string, LocalSimulation>>(LOCALS_KEY, {}),
  pendingServerDeletes: loadJson<string[]>(PENDING_DELETES_KEY, []),
})

export const lastProjectDeleteError = ref('')

for (const builtinItem of [...builtinReplayProjects].reverse()) {
  const existing = state.projects.find((p) => p.id === builtinItem.id && p.mode === 'replay')
  if (!existing) {
    state.projects.unshift({ ...builtinItem })
  } else {
    existing.builtin = true
    existing.title = builtinItem.title
    existing.config = builtinItem.config
  }
}

function persist() {
  saveJson(LOCALS_KEY, state.locals)
  saveJson(PROJECTS_KEY, state.projects)
  saveJson(PENDING_DELETES_KEY, state.pendingServerDeletes)
}

// Read the latest storage rather than event.newValue. Several changes can be
// in flight while a background tab is suspended. Never echo a received change.
if (typeof window !== 'undefined') {
  window.addEventListener('storage', (event) => {
    if (event.key === LOCALS_KEY) {
      const latest = loadJson<Record<string, LocalSimulation>>(LOCALS_KEY, {})
      if (latest && typeof latest === 'object' && !Array.isArray(latest)) state.locals = latest
    } else if (event.key === PROJECTS_KEY) {
      const latest = loadJson<SidebarProject[]>(PROJECTS_KEY, [])
      if (Array.isArray(latest)) state.projects = latest
    } else if (event.key === PENDING_DELETES_KEY) {
      const latest = loadJson<string[]>(PENDING_DELETES_KEY, [])
      if (Array.isArray(latest)) state.pendingServerDeletes = latest
    }
  })
}

export const allProjects = computed(() => {
  return [...state.projects].sort((a, b) => {
    if (a.pinned !== b.pinned) return a.pinned ? -1 : 1
    return b.updatedAt - a.updatedAt
  })
})

export function findProject(mode: ProjectMode, id: string) {
  return state.projects.find((p) => p.mode === mode && p.id === id)
}

function cleanupProjectFeedback(mode: ProjectMode, id: string): void {
  deleteSessionFeedback(`${mode}:${id}`)
  deleteSessionFeedback(id)
}

function cleanupProjectSideStorage(mode: ProjectMode, id: string): void {
  if (mode === 'live') {
    removeLiveRoleOverrides(id)
  }
  try {
    const topo = loadJson<Record<string, unknown>>(TOPOLOGY_KEY, {})
    if (id in topo) {
      delete topo[id]
      saveJson(TOPOLOGY_KEY, topo)
    }
    localStorage.removeItem(THINKING_SESSION_PREFIX + id)
  } catch {
    // Ignore restricted storage environments
  }
}

function addPendingServerDelete(id: string) {
  if (!state.pendingServerDeletes.includes(id)) {
    state.pendingServerDeletes.push(id)
    persist()
  }
}

function removePendingServerDelete(id: string) {
  const idx = state.pendingServerDeletes.indexOf(id)
  if (idx !== -1) {
    state.pendingServerDeletes.splice(idx, 1)
    persist()
  }
}

export function getPendingServerDeletes(): string[] {
  return [...state.pendingServerDeletes]
}

function toServerProject(item: SidebarProject): ServerProjectRecord {
  return {
    id: item.id,
    mode: item.mode,
    title: item.title,
    pinned: item.pinned,
    updatedAt: item.updatedAt,
    config: item.config as Record<string, unknown> | undefined,
    liveStatus: item.liveStatus,
    liveTurns: item.liveTurns,
    liveMaxTurns: item.liveMaxTurns,
    liveRoles: item.liveRoles,
  }
}

function mirrorProjectToServer(item: SidebarProject) {
  if (!isServerAuthenticated.value || item.builtin || item.mode !== 'live') return
  void upsertMyServerProject(toServerProject(item)).catch(() => {})
}

export async function syncProjectsWithServer(): Promise<number> {
  if (!isServerAuthenticated.value) return 0
  // Flush any deferred server deletions before pulling remote projects so deleted
  // items are never resurrected by a stale server snapshot.
  for (const pendingId of [...state.pendingServerDeletes]) {
    try {
      await deleteMyServerProject(pendingId)
      removePendingServerDelete(pendingId)
    } catch {
      // Keep queued for the next sync attempt.
    }
  }
  const pendingSet = new Set(state.pendingServerDeletes)
  const remote = (await fetchMyServerProjects()).filter((r) => !pendingSet.has(r.id))
  const remoteLiveIds = new Set(remote.filter((p) => p.mode === 'live').map((p) => p.id))
  state.projects = state.projects.filter((p) => p.mode !== 'live' || remoteLiveIds.has(p.id))
  for (const r of remote) {
    const existing = findProject(r.mode, r.id)
    if (existing) {
      if (r.updatedAt >= existing.updatedAt) {
        existing.title = r.title
        existing.pinned = Boolean(r.pinned)
        existing.updatedAt = r.updatedAt
        if (r.config) existing.config = r.config as unknown as InterviewConfig
        if (r.liveStatus) existing.liveStatus = r.liveStatus
        if (typeof r.liveTurns === 'number') existing.liveTurns = r.liveTurns
        if (typeof r.liveMaxTurns === 'number') existing.liveMaxTurns = r.liveMaxTurns
        if (r.liveRoles) existing.liveRoles = r.liveRoles
      }
    } else {
      state.projects.unshift({
        id: r.id,
        mode: r.mode,
        title: r.title,
        pinned: Boolean(r.pinned),
        updatedAt: r.updatedAt,
        config: r.config as unknown as InterviewConfig | undefined,
        liveStatus: r.liveStatus,
        liveTurns: r.liveTurns,
        liveMaxTurns: r.liveMaxTurns,
        liveRoles: r.liveRoles,
      })
    }
  }
  persist()
  return remote.length
}

export function clearSyncedServerProjects(): void {
  state.projects = state.projects.filter((p) => p.mode !== 'live')
  state.pendingServerDeletes = []
  persist()
}

export function togglePinProject(mode: ProjectMode, id: string) {
  const item = findProject(mode, id)
  if (!item) return
  item.pinned = !item.pinned
  persist()
  mirrorProjectToServer(item)
}

export function renameProject(mode: ProjectMode, id: string, title: string) {
  const clean = title.trim()
  if (!clean) return
  const item = findProject(mode, id)
  if (!item) return
  item.title = clean
  item.updatedAt = Date.now()
  if (mode === 'local' && state.locals[id]) {
    state.locals[id].title = clean
  }
  persist()
  mirrorProjectToServer(item)
}

function removeLocalProjectState(mode: ProjectMode, id: string): boolean {
  const index = state.projects.findIndex((p) => p.mode === mode && p.id === id)
  if (index === -1 || state.projects[index].builtin) return false
  state.projects.splice(index, 1)
  if (mode === 'local') delete state.locals[id]
  cleanupProjectFeedback(mode, id)
  cleanupProjectSideStorage(mode, id)
  persist()
  return true
}

export function deleteProject(mode: ProjectMode, id: string): boolean {
  lastProjectDeleteError.value = ''
  if (!removeLocalProjectState(mode, id)) return false
  if (mode === 'live' && isServerAuthenticated.value) {
    addPendingServerDelete(id)
    void deleteMyServerProject(id)
      .then(() => {
        removePendingServerDelete(id)
      })
      .catch((error) => {
        const msg = error instanceof Error ? error.message : '云端删除失败'
        lastProjectDeleteError.value = `已从本机移除，但云端同步删除失败（${msg}），将在下次同步时重试。`
      })
  }
  return true
}

export async function deleteProjectWithStatus(mode: ProjectMode, id: string): Promise<ProjectDeleteOutcome> {
  lastProjectDeleteError.value = ''
  if (!removeLocalProjectState(mode, id)) {
    return { deleted: false, remoteSynced: true }
  }
  if (mode === 'live' && isServerAuthenticated.value) {
    addPendingServerDelete(id)
    try {
      await deleteMyServerProject(id)
      removePendingServerDelete(id)
      return { deleted: true, remoteSynced: true }
    } catch (error) {
      const msg = error instanceof Error ? error.message : '云端删除失败'
      const notice = `已从本机移除，但云端同步删除失败（${msg}），将在下次同步时重试。`
      lastProjectDeleteError.value = notice
      return { deleted: true, remoteSynced: false, error: notice }
    }
  }
  return { deleted: true, remoteSynced: true }
}

export function registerLiveProject(snapshot: SessionSnapshot) {
  const existing = findProject('live', snapshot.id)
  const active = { ...snapshot.config }
  for (const turn of snapshot.turns) {
    if (!turn.isSupplement) continue
    for (const change of turn.stateChanges) {
      if (change.field === '当前目标' && typeof change.after === 'string') active.goal = change.after
      if (change.field === '每周时间' && typeof change.after === 'number') active.weeklyHours = change.after
      if (change.field === '可用时段与限制' && Array.isArray(change.after)) active.constraints = change.after.map(String)
    }
  }
  const title = active.goal.slice(0, 22) || '实时圆桌'
  const progressCount = snapshot.progress.completedRounds ?? snapshot.turns.length
  let target: SidebarProject
  if (existing) {
    existing.updatedAt = Date.now()
    if (existing.title === existing.config?.goal.slice(0, 22)) existing.title = title
    existing.config = active
    existing.liveStatus = snapshot.status
    existing.liveTurns = progressCount
    existing.liveMaxTurns = snapshot.config.maxTurns
    existing.liveRoles = snapshot.roles
    target = existing
  } else {
    target = {
      id: snapshot.id,
      mode: 'live',
      title,
      pinned: false,
      updatedAt: Date.now(),
      config: active,
      liveStatus: snapshot.status,
      liveTurns: progressCount,
      liveMaxTurns: snapshot.config.maxTurns,
      liveRoles: snapshot.roles,
    }
    state.projects.unshift(target)
  }
  persist()
  mirrorProjectToServer(target)
}

function resolveLocalRoles(
  roleIds: string[],
  roleOverrides?: Record<string, Partial<Pick<RoleSnapshot, 'name' | 'expertise' | 'knowledgeBoundary'>>>,
) {
  return roleIds
    .map((roleId) => {
      const found = defaultLocalCatalog.roles.find((role) => role.id === roleId)
      if (!found) return undefined
      const override = roleOverrides?.[roleId]
      return override
        ? {
            ...found,
            name: override.name?.trim() || found.name,
            expertise: override.expertise?.trim() || found.expertise,
            knowledgeBoundary: override.knowledgeBoundary?.trim() || found.knowledgeBoundary,
          }
        : { ...found }
    })
    .filter((role): role is RoleSnapshot => Boolean(role))
}

function validLocalRoles(roles: RoleSnapshot[], roleIds: string[]) {
  return (
    roles.length >= 2 &&
    roles.length <= 6 &&
    roles.length === roleIds.length &&
    new Set(roleIds).size === roleIds.length &&
    roles.some((role) => role.type === 'student') &&
    roles.some((role) => role.type === 'teacher')
  )
}

export function createLocalProject(
  config: InterviewConfig,
  roleIds: string[],
  customTitle?: string,
  roleOverrides?: Record<string, Partial<Pick<RoleSnapshot, 'name' | 'expertise' | 'knowledgeBoundary'>>>,
  topology: OrchestratorTopology = 'supervisor',
) {
  const id = `local-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`
  const resolvedRoles = resolveLocalRoles(roleIds, roleOverrides)
  const roles = validLocalRoles(resolvedRoles, roleIds)
    ? resolvedRoles
    : [defaultLocalCatalog.roles[0], defaultLocalCatalog.roles[1], defaultLocalCatalog.roles[2]]

  const title = (customTitle?.trim() || config.goal.trim()).slice(0, 24) || '新建圆桌访谈'
  const sim = buildLocalSimulation(id, title, config, roles, topology)
  state.locals[id] = sim
  state.projects.unshift({
    id,
    mode: 'local',
    title,
    pinned: false,
    updatedAt: Date.now(),
    config: sim.snapshots[0].config,
  })
  persist()
  return id
}

export function updateLocalRoles(id: string, roleIds: string[]) {
  const sim = state.locals[id]
  if (!sim || sim.frame !== 0) return false
  const roles = resolveLocalRoles(roleIds)
  if (!validLocalRoles(roles, roleIds)) return false
  state.locals[id] = buildLocalSimulation(id, sim.title, sim.snapshots[0].config, roles, sim.topology)
  persist()
  return true
}

export function getLocalSimulation(id: string) {
  return state.locals[id]
}

export function getLocalSnapshot(id: string): SessionSnapshot | undefined {
  const sim = state.locals[id]
  if (!sim) return undefined
  return sim.snapshots[sim.frame] ?? sim.snapshots[sim.snapshots.length - 1]
}

function syncProjectFrame(project: SidebarProject, sim: LocalSimulation) {
  const config = sim.snapshots[sim.frame].config
  if (project.title === project.config?.goal.trim().slice(0, 24)) {
    project.title = config.goal.trim().slice(0, 24)
    sim.title = project.title
  }
  project.config = config
}

export function advanceLocalSimulation(id: string) {
  const sim = state.locals[id]
  if (!sim) return
  if (sim.frame < sim.snapshots.length - 1) {
    sim.frame++
    const project = findProject('local', id)
    if (project) {
      syncProjectFrame(project, sim)
      project.updatedAt = Date.now()
    }
    persist()
  }
}

export function resetLocalSimulation(id: string) {
  const sim = state.locals[id]
  if (!sim) return
  sim.frame = 0
  const project = findProject('local', id)
  if (project) syncProjectFrame(project, sim)
  persist()
}

export function appendLocalFollowUp(id: string, text: string, options?: LocalFollowUpOptions) {
  const sim = state.locals[id]
  const current = getLocalSnapshot(id)
  const message = text.trim()
  if (!sim || !current || !message) return
  const next = buildLocalSimulation(id, sim.title, current.config, current.roles, sim.topology, { sim, message, options })
  Object.assign(sim, next)
  const project = findProject('local', id)
  if (project) {
    project.updatedAt = Date.now()
    project.title = next.title
    project.config = next.snapshots[next.frame].config
  }
  persist()
}

export function completeLocalProject(id: string): SessionSnapshot | undefined {
  const sim = state.locals[id]
  if (!sim) return undefined
  const current = sim.snapshots[sim.frame] ?? sim.snapshots[sim.snapshots.length - 1]
  if (!current) return undefined
  if (current.status === 'completed') {
    sim.result = buildResultFromTurns(sim.id, current.config, current.roles, current.turns, sim.evidence)
    persist()
    return current
  }

  const completed = current.progress.completedRounds ?? 0
  const finalProgress = {
    ...current.progress,
    completedRounds: completed,
    remainingTurns: current.config.maxTurns - completed,
  }
  const finalizedTurns = current.turns.map((turn, idx) =>
    idx === current.turns.length - 1 ? { ...turn, progressAfter: { ...finalProgress } } : turn,
  )
  const finalizedSnap: SessionSnapshot = {
    ...current,
    status: 'completed',
    stage: 'done',
    version: current.version + 1,
    progress: finalProgress,
    turns: finalizedTurns,
    endReason: 'topics_resolved',
  }

  sim.snapshots = [...sim.snapshots.slice(0, sim.frame + 1), finalizedSnap]
  sim.frame = sim.snapshots.length - 1
  sim.result = buildResultFromTurns(sim.id, finalizedSnap.config, finalizedSnap.roles, finalizedSnap.turns, sim.evidence)

  const project = findProject('local', id)
  if (project) project.updatedAt = Date.now()
  persist()
  return finalizedSnap
}

export function getLocalExport(id: string) {
  const sim = state.locals[id]
  if (!sim) throw new Error('找不到此本地圆桌项目。')
  const snap = getLocalSnapshot(id)!
  const { schemaVersion, roles, turns, ...session } = snap
  const syncedResult = buildResultFromTurns(sim.id, snap.config, roles, turns, sim.evidence)
  return readExport(
    {
      schemaVersion,
      exportedAt: new Date().toISOString(),
      source: {
        synthetic: true,
        mode: 'replay',
        caseId: sim.id,
        caseVersion: 'local-3',
      },
      session,
      roles,
      turns,
      result: syncedResult,
      evidence: sim.evidence,
    },
    snap.id,
    'replay',
  )
}

export function resetProjectSession(mode: ProjectMode, id: string) {
  if (mode === 'replay') resetReplay(findReplayCase(id) ?? defaultReplayCase, true)
  else if (mode === 'local') resetLocalSimulation(id)
}

const activePlayingProjectKey = ref<string | null>(null)

export function setActivePlayingProject(key: string | null) {
  activePlayingProjectKey.value = key
}

export interface ProjectSummaryMeta {
  progressPercent: number
  status: 'running' | 'completed'
  isFlowing: boolean
  roles: RoleSnapshot[]
  turnText: string
}

export function getProjectSummary(project: SidebarProject): ProjectSummaryMeta {
  const key = `${project.mode}:${project.id}`
  if (project.mode === 'replay') {
    const targetCase = findReplayCase(project.id) ?? defaultReplayCase
    const snap = replayFrame(targetCase)
    const maxTurns = Math.max(1, snap.config.maxTurns || 4)
    const count = Math.min(maxTurns, Math.max(0, snap.progress.completedRounds ?? snap.turns.length))
    const completed = snap.status === 'completed' || count >= maxTurns
    return {
      progressPercent: Math.min(100, Math.round((count / maxTurns) * 100)),
      status: completed ? 'completed' : 'running',
      isFlowing: !completed && activePlayingProjectKey.value === key,
      roles: snap.roles,
      turnText: `${count}/${maxTurns} 轮`,
    }
  }
  if (project.mode === 'local') {
    const snap = getLocalSnapshot(project.id)
    if (snap) {
      const maxTurns = Math.max(1, snap.config.maxTurns || 4)
      const count = Math.min(maxTurns, Math.max(0, snap.progress.completedRounds ?? snap.turns.length))
      const completed = snap.status === 'completed' || count >= maxTurns
      return {
        progressPercent: Math.min(100, Math.round((count / maxTurns) * 100)),
        status: completed ? 'completed' : 'running',
        isFlowing: !completed && activePlayingProjectKey.value === key,
        roles: snap.roles,
        turnText: `${count}/${maxTurns} 轮`,
      }
    }
  }
  if (project.mode === 'live') {
    const maxTurns = Math.max(1, project.liveMaxTurns || project.config?.maxTurns || 4)
    const count = Math.min(maxTurns, Math.max(0, project.liveTurns ?? 0))
    const completed = project.liveStatus === 'completed' || (project.liveStatus === undefined && count >= maxTurns)
    const activelyRunning = !completed && (project.liveStatus === 'queued' || project.liveStatus === 'running')
    const rawPercent = Math.round((count / maxTurns) * 100)
    return {
      progressPercent: completed ? 100 : Math.min(96, Math.max(14, rawPercent)),
      status: completed ? 'completed' : 'running',
      isFlowing: activelyRunning,
      roles: project.liveRoles?.length ? project.liveRoles : defaultLocalCatalog.roles.slice(0, 3),
      turnText: completed ? '已完成' : `${count}/${maxTurns} 轮`,
    }
  }
  return {
    progressPercent: 100,
    status: 'completed',
    isFlowing: false,
    roles: defaultLocalCatalog.roles.slice(0, 3),
    turnText: '已完成',
  }
}
