<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import {
  ArrowLeft,
  ArrowRight,
  Check,
  Layers,
  Pen,
  Play,
  Refresh,
  Sliders,
  Sparkles,
  Stop,
  Users,
  VolumeUp,
  X,
} from 'reicon-vue'
import AppIcon from '../../components/AppIcon.vue'
import { vPress } from '../../services/motion'
import { persistLiveRoleOverrides } from '../../services/roleDisplay'
import SelectMenu from '../../components/SelectMenu.vue'
import LiquidComposer from '../../components/LiquidComposer.vue'
import ParticipantEditDialog from '../../components/ParticipantEditDialog.vue'
import StudentAccordion from '../../components/StudentAccordion.vue'
import TeacherPickerStrip from '../../components/TeacherPickerStrip.vue'
import { catalogErrors, type Catalog, type OrchestratorTopology } from '../../domain/catalog'
import type { DiscussionDepth, InterviewConfig, RoleSnapshot } from '../../domain/interview'
import { avatarImage } from '../../services/avatars'
import { resetHeaderState } from '../../services/headerState'
import {
  activeLiveBaseUrl,
  createLive,
  getCatalog,
  getThinkingSummaryPref,
  listLiveModels,
  LiveError,
  matchLivePersonas,
  probeLiveBaseUrl,
  recommendLiveQuestions,
  recommendLiveTeachers,
  setThinkingSummaryPref,
  type LiveModelOption,
} from '../../services/live'
import { recordLastRoundtable } from '../../services/onboarding'
import {
  buildRecommendedLineup,
  buildStudentSelfIntro,
  mergeBackendTeacherRecommendations,
  mergeLepisMatchReasons,
  rankStudentPersonasWithScore,
  recommendTeachers,
  STUDENT_PERSONAS,
  suggestQuestions,
  teacherMetadata,
  type BackendTeacherRecommendation,
  type MergedStudentMatch,
  type StudentPersona,
} from '../../services/personas'
import { createLocalProject, defaultLocalCatalog, registerLiveProject } from '../../services/projects'
import { replayCases, type ReplayCase } from '../../services/replay'
import { getRoleTheme } from '../../services/roleTheme'
import { isServerAuthenticated, serverModeState, type LepisArchetypeMatch } from '../../services/serverMode'
import { rolesForStage } from '../../services/campusAppearance'
import { configureStage } from '../../services/stageState'
import { stopSpeech, toggleSpeak, ttsState } from '../../services/tts'
import '../../styles/setup-persona.css'

type SetupStep = 'student' | 'teachers' | 'question'

interface PendingLepisPersonaDraft {
  personaId?: string
  syntheticName?: string
  clusterName?: string
  highlights?: string[]
  speakingStyle?: string
  appliedAt?: number
}

const PENDING_LEPIS_PERSONA_KEY = 'zhiwu:pending-lepis-persona:v1'
const SESSION_TOPOLOGY_KEY = 'zhiwu:session-topology:v1'

const DEPTH_OPTIONS: ReadonlyArray<{ key: DiscussionDepth; value: number; title: string; subtitle: string }> = [
  { key: 'brief', value: 4, title: '简短', subtitle: '4 轮 · 快速聚焦' },
  { key: 'standard', value: 6, title: '标准', subtitle: '6 轮 · 充分权衡' },
  { key: 'deep', value: 8, title: '深入', subtitle: '8 轮 · 深度交锋' },
]

const TOPOLOGY_OPTIONS: ReadonlyArray<{
  value: OrchestratorTopology
  title: string
  desc: string
}> = [
  { value: 'supervisor', title: '主持调度', desc: '按目标与约束选出主答和补充导师' },
  { value: 'selector', title: '防连麦点名', desc: '逐席评估举手相关性，避免重复表达' },
  { value: 'parallel_fanout', title: '并行共识', desc: '按同一问题独立判断，再对比取舍' },
  { value: 'swarm', title: '自由交接', desc: '优先交给能补充不同判断的导师' },
]

const MAJORS = ['软件工程', '计算机科学与技术', '人工智能', '数据科学', '信息管理', '自动化', '电子信息']
const GRADE_OPTIONS = [
  { value: 1, label: '大一' },
  { value: 2, label: '大二' },
  { value: 3, label: '大三' },
  { value: 4, label: '大四' },
  { value: 5, label: '研一' },
]
const majorOptions = computed(() =>
  [...new Set([...MAJORS, config.value.major])].map(value => ({ value, label: value })),
)
const hourOptions = computed(() =>
  [...new Set([1, 2, 4, 6, 8, 10, 12, 16, config.value.weeklyHours])]
    .sort((a, b) => a - b)
    .map(value => ({ value, label: `每周 ${value} 小时`, shortLabel: `${value}h/周` })),
)

const route = useRoute()
const router = useRouter()

const catalog = ref<Catalog>(defaultLocalCatalog)
const liveAvailable = ref(false)
const step = ref<SetupStep>('student')
const sheet = ref<HTMLElement>()
watch(step, () => sheet.value?.scrollTo({ top: 0, behavior: 'instant' }), { flush: 'post' })
const customStudentMode = ref(false)
const displayedPersonas = ref<StudentPersona[]>([...STUDENT_PERSONAS])
const personaSimilarity = ref<Record<string, number>>({})
const personaReasonsMap = ref<Record<string, string[]>>({})
const selectedPersonaId = ref<string>(STUDENT_PERSONAS[0].id)
const expandedPersonaId = ref('')

const config = ref<InterviewConfig>({
  major: STUDENT_PERSONAS[0].major,
  grade: STUDENT_PERSONAS[0].grade,
  goal: '',
  weeklyHours: STUDENT_PERSONAS[0].weeklyHours,
  maxTurns: 6,
  courses: [...STUDENT_PERSONAS[0].courses],
  background: STUDENT_PERSONAS[0].background,
  constraints: [STUDENT_PERSONAS[0].riskFocus],
})

const selectedDepth = ref<DiscussionDepth>('standard')
const availableModels = ref<LiveModelOption[]>([])
const selectedModelId = ref('')
const showThinkingSummary = ref<boolean>(getThinkingSummaryPref())
const livePersonaMatches = ref<LepisArchetypeMatch[]>([])
const liveTeacherRecs = ref<BackendTeacherRecommendation[]>([])
const liveQuestions = ref<string[]>([])
const loadingRemoteMatch = ref(false)
const loadingRemoteTeachers = ref(false)
const loadingRemoteQuestions = ref(false)

const selectedTopology = ref<OrchestratorTopology>('supervisor')
const customBackground = ref('')
const selectedTeacherIds = ref<string[]>([])
const customRoles = ref<Record<string, RoleSnapshot>>({})
const submitting = ref(false)
const submitError = ref('')
const questionSeedOffset = ref(0)

// Interactive banners & UX feedback state
const appliedLepisBanner = ref<{ name: string; cluster: string; highlights: string[] } | null>(null)
const matchRefreshedHint = ref('')
const roleEditNotice = ref('')
const teacherDragging = ref(false)
const participantEditDialog = ref<InstanceType<typeof ParticipantEditDialog>>()

let matchDebounceTimer: number | undefined
let matchHintTimer: number | undefined
let roleNoticeTimer: number | undefined
let teacherRecTimer: number | undefined
let questionRecTimer: number | undefined
let personaMatchReqSeq = 0
let teacherRecReqSeq = 0
let questionRecReqSeq = 0

function selectDepth(opt: (typeof DEPTH_OPTIONS)[number]) {
  selectedDepth.value = opt.key
  config.value.maxTurns = opt.value
}

function toggleThinkingSummary() {
  showThinkingSummary.value = !showThinkingSummary.value
  setThinkingSummaryPref(showThinkingSummary.value)
}

function gradeChar(grade: number) {
  return ['一', '二', '三', '四', '五'][Math.max(0, Math.min(4, grade - 1))] ?? String(grade)
}

function shortRoleName(name: string) {
  return name.split('·')[0]?.trim() || name
}

const studentBaseRole = computed<RoleSnapshot>(() => {
  const fromCatalog = catalog.value.roles.find((r) => r.type === 'student') ?? defaultLocalCatalog.roles[0]
  if (customStudentMode.value) {
    const grade = GRADE_OPTIONS.find(item => item.value === config.value.grade)
    return {
      ...fromCatalog,
      name: appliedLepisBanner.value?.name ? `${appliedLepisBanner.value.name} · 参考` : '我 · 学生',
      expertise: `${config.value.major} · 大${gradeChar(config.value.grade)}`,
      knowledgeBoundary: customBackground.value.trim() || '本人已修课程、时间安排与真实困惑',
    }
  }
  const persona = STUDENT_PERSONAS.find((p) => p.id === selectedPersonaId.value) ?? STUDENT_PERSONAS[0]
  return {
    ...fromCatalog,
    name: persona.name,
    expertise: persona.shortTag,
    knowledgeBoundary: persona.background,
  }
})

const selectedTeachers = computed<RoleSnapshot[]>(() => {
  return selectedTeacherIds.value
    .map((id) => customRoles.value[id] ?? catalog.value.roles.find((r) => r.id === id))
    .filter((r): r is RoleSnapshot => Boolean(r && r.type === 'teacher'))
})

const seatedRoles = computed<RoleSnapshot[]>(() => {
  const student = customRoles.value[studentBaseRole.value.id] ?? studentBaseRole.value
  if (step.value === 'student') return [student]
  return [student, ...selectedTeachers.value]
})

const studentContext = computed(() => {
  if (customStudentMode.value) {
    return {
      major: config.value.major,
      grade: config.value.grade,
      weeklyHours: config.value.weeklyHours,
      background: customBackground.value,
      goal: config.value.goal,
      courses: config.value.courses,
      constraints: config.value.constraints,
      tags: [] as string[],
    }
  }
  const persona = STUDENT_PERSONAS.find((p) => p.id === selectedPersonaId.value) ?? STUDENT_PERSONAS[0]
  return {
    major: persona.major,
    grade: persona.grade,
    weeklyHours: persona.weeklyHours,
    background: persona.background,
    goal: config.value.goal || persona.confusion,
    courses: persona.courses,
    constraints: [persona.riskFocus],
    tags: persona.tags,
  }
})

const customSelfIntroPreview = computed(() =>
  buildStudentSelfIntro({
    name: appliedLepisBanner.value?.name || '我',
    major: config.value.major,
    grade: config.value.grade,
    weeklyHours: config.value.weeklyHours,
    background: customBackground.value,
    goal: config.value.goal,
  }),
)

const isSpeakingCustomPreview = computed(() => ttsState.speakingKey === 'custom-stu-preview')

function handleSpeakCustomIntro() {
  toggleSpeak('custom-stu-preview', customSelfIntroPreview.value, 'stu-default', '我')
}

const topMatchedPersona = computed(() => displayedPersonas.value[0] ?? STUDENT_PERSONAS[0])

const activeDepthMeta = computed(
  () => DEPTH_OPTIONS.find((item) => item.key === selectedDepth.value) ?? DEPTH_OPTIONS[1],
)

const activeModelMeta = computed(
  () => availableModels.value.find((m) => m.id === selectedModelId.value) ?? availableModels.value[0],
)

const rankedTeachers = computed(() => {
  const localRanked = recommendTeachers(studentContext.value, catalog.value.roles)
  if (liveAvailable.value && liveTeacherRecs.value.length) {
    return mergeBackendTeacherRecommendations(localRanked, liveTeacherRecs.value)
  }
  return localRanked
})

const recommendedLineup = computed(() =>
  buildRecommendedLineup(
    rankedTeachers.value,
    studentContext.value,
    Math.min(3, Math.max(2, rankedTeachers.value.length)),
  ),
)

const isUsingRecommendedLineup = computed(() => {
  const recIds = recommendedLineup.value.roleIds
  if (!recIds.length || selectedTeacherIds.value.length !== recIds.length) return false
  return recIds.every((id) => selectedTeacherIds.value.includes(id))
})

const activeCoverageDimensions = computed(() => {
  if (!selectedTeachers.value.length) return recommendedLineup.value.coverageDimensions
  return Array.from(
    new Set(selectedTeachers.value.map((t) => teacherMetadata(t).complementaryTag)),
  )
})

const activeConflictHint = computed(() => {
  if (!selectedTeachers.value.length) return recommendedLineup.value.conflictHint
  if (selectedTeachers.value.length === 1) {
    const only = selectedTeachers.value[0]
    const theme = getRoleTheme(only.id, only.name, only.expertise)
    return `当前仅入席「${theme.stanceTag}」单一视角，建议再邀请 1–2 位不同立场导师触发观点碰撞。`
  }
  const tags = new Set(selectedTeachers.value.flatMap((t) => teacherMetadata(t).tags))
  if (tags.has('保研') && tags.has('求职')) {
    return '保研时间节点与求职回报视角正面交锋，帮你看清双线冲突与止损开关。'
  }
  if (tags.has('科研') && tags.has('工程')) {
    return '学术壁垒与工程落地双视角对撞，避免单一立场盲区。'
  }
  const stances = Array.from(
    new Set(selectedTeachers.value.map((t) => getRoleTheme(t.id, t.name, t.expertise).stanceTag)),
  )
  return `${stances.slice(0, 3).join(' × ')} 多视角同席推演，兼顾执行步骤与风险边界。`
})

const recommendedQuestions = computed(() => {
  const localList = suggestQuestions(studentContext.value, selectedTeachers.value)
  const source = liveAvailable.value && liveQuestions.value.length >= 2
    ? liveQuestions.value
    : liveAvailable.value && liveQuestions.value.length
      ? Array.from(new Set([...liveQuestions.value, ...localList]))
      : localList
  if (!source.length) return []
  const shift = questionSeedOffset.value % source.length
  const rotated = [...source.slice(shift), ...source.slice(0, shift)]
  return rotated.slice(0, 4)
})

const activeTopologyMeta = computed(
  () => TOPOLOGY_OPTIONS.find((item) => item.value === selectedTopology.value) ?? TOPOLOGY_OPTIONS[0],
)

const canProceedToQuestion = computed(() => selectedTeachers.value.length >= 1)
const goalTooShort = computed(() => {
  const len = config.value.goal.trim().length
  return len > 0 && len < 2
})
const canStartMeeting = computed(
  () => config.value.goal.trim().length >= 2 && selectedTeachers.value.length >= 1 && !submitting.value,
)

function applyMergedMatches(merged: MergedStudentMatch[], autoSelectTop = false) {
  displayedPersonas.value = merged.map((item) => item.persona)
  const simMap: Record<string, number> = {}
  const reasonsMap: Record<string, string[]> = {}
  for (const item of merged) {
    simMap[item.persona.id] = item.similarity
    reasonsMap[item.persona.id] = item.reasons
  }
  personaSimilarity.value = simMap
  personaReasonsMap.value = reasonsMap
  if (autoSelectTop && displayedPersonas.value[0]) {
    selectedPersonaId.value = displayedPersonas.value[0].id
    expandedPersonaId.value = selectedPersonaId.value
    if (!customStudentMode.value) applyPersonaToConfig(displayedPersonas.value[0])
  }
}

function recomputeStudentMatches(autoSelectTop = false, showHint = false) {
  const textSignal = customStudentMode.value
    ? customBackground.value
    : `${config.value.background ?? ''} ${config.value.goal}`
  const scored = rankStudentPersonasWithScore({
    text: textSignal,
    major: config.value.major,
    grade: config.value.grade,
    weeklyHours: config.value.weeklyHours,
  })
  const remoteBase = livePersonaMatches.value.length
    ? livePersonaMatches.value
    : serverModeState.profileData?.lepis_matches
  const merged = mergeLepisMatchReasons(scored, remoteBase)
  applyMergedMatches(merged, autoSelectTop)
  if (showHint) {
    window.clearTimeout(matchHintTimer)
    matchRefreshedHint.value = `已匹配最相似画像：${merged[0]?.persona.name ?? ''}`
    matchHintTimer = window.setTimeout(() => {
      matchRefreshedHint.value = ''
    }, 2800)
  }

  if (liveAvailable.value) {
    const seq = ++personaMatchReqSeq
    loadingRemoteMatch.value = true
    void matchLivePersonas({
      major: config.value.major,
      grade: config.value.grade,
      weeklyHours: config.value.weeklyHours,
      goal: config.value.goal,
      text: textSignal,
      background: customStudentMode.value ? customBackground.value : config.value.background,
      courses: config.value.courses,
      topK: 6,
    })
      .then((matches) => {
        if (seq !== personaMatchReqSeq || !matches.length) return
        livePersonaMatches.value = matches
        const refreshed = mergeLepisMatchReasons(scored, matches)
        applyMergedMatches(refreshed, autoSelectTop)
        if (showHint) {
          window.clearTimeout(matchHintTimer)
          const topRemote = matches[0]
          matchRefreshedHint.value = topRemote
            ? `服务端相似度排序：${topRemote.synthetic_name}（${Math.round(topRemote.match_percentage)}%）`
            : `已匹配最相似画像：${refreshed[0]?.persona.name ?? ''}`
          matchHintTimer = window.setTimeout(() => {
            matchRefreshedHint.value = ''
          }, 3200)
        }
      })
      .catch(() => {
        // Offline or backend unavailable: gracefully keep local matches
      })
      .finally(() => {
        if (seq === personaMatchReqSeq) loadingRemoteMatch.value = false
      })
  }
}

function scheduleRemoteTeacherRecs() {
  window.clearTimeout(teacherRecTimer)
  if (!liveAvailable.value) {
    liveTeacherRecs.value = []
    return
  }
  teacherRecTimer = window.setTimeout(() => {
    const seq = ++teacherRecReqSeq
    loadingRemoteTeachers.value = true
    const ctx = studentContext.value
    void recommendLiveTeachers({
      major: ctx.major,
      grade: ctx.grade,
      weeklyHours: ctx.weeklyHours,
      goal: ctx.goal || '',
      background: ctx.background || '',
      courses: ctx.courses ?? [],
      constraints: ctx.constraints ?? [],
      topK: 8,
    })
      .then((list) => {
        if (seq !== teacherRecReqSeq) return
        liveTeacherRecs.value = list
      })
      .catch(() => {
        // Fallback smoothly to local recommendTeachers
      })
      .finally(() => {
        if (seq === teacherRecReqSeq) loadingRemoteTeachers.value = false
      })
  }, 180)
}

function scheduleRemoteQuestions(forceImmediate = false) {
  window.clearTimeout(questionRecTimer)
  if (!liveAvailable.value) {
    liveQuestions.value = []
    return
  }
  const run = () => {
    const seq = ++questionRecReqSeq
    loadingRemoteQuestions.value = true
    const ctx = studentContext.value
    void recommendLiveQuestions({
      major: ctx.major,
      grade: ctx.grade,
      weeklyHours: ctx.weeklyHours,
      goal: ctx.goal || '',
      background: ctx.background || '',
      courses: ctx.courses ?? [],
      constraints: ctx.constraints ?? [],
      topK: 5,
    })
      .then((qs) => {
        if (seq !== questionRecReqSeq || !qs.length) return
        liveQuestions.value = qs
      })
      .catch(() => {
        // Fallback smoothly to local suggestQuestions
      })
      .finally(() => {
        if (seq === questionRecReqSeq) loadingRemoteQuestions.value = false
      })
  }
  if (forceImmediate) run()
  else questionRecTimer = window.setTimeout(run, 220)
}

function rotateRecommendedQuestions() {
  questionSeedOffset.value += 1
  if (liveAvailable.value && !liveQuestions.value.length) {
    scheduleRemoteQuestions(true)
  }
}

function scheduleDebouncedMatch() {
  window.clearTimeout(matchDebounceTimer)
  matchDebounceTimer = window.setTimeout(() => {
    recomputeStudentMatches(false, false)
  }, 260)
}

function setDropzoneHighlight(active: boolean) {
  const zone = document.querySelector<HTMLElement>('[data-roundtable-dropzone]')
  if (zone) zone.classList.toggle('is-role-dragover', active)
}

function handleTeacherDragState(active: boolean) {
  teacherDragging.value = active
  setDropzoneHighlight(active)
}

function handleSaveCustomRole(updated: RoleSnapshot) {
  customRoles.value = { ...customRoles.value, [updated.id]: updated }
  window.clearTimeout(roleNoticeTimer)
  roleEditNotice.value = `已保存「${shortRoleName(updated.name)}」的自定义称呼与专长，将在本场圆桌展示中生效。`
  roleNoticeTimer = window.setTimeout(() => {
    roleEditNotice.value = ''
  }, 4200)
}

function openEditTeacher(role: RoleSnapshot) {
  void participantEditDialog.value?.open(role)
}

function syncStage() {
  const cameraMode = step.value === 'student' ? 'student-third-person' : 'setup-invite'
  configureStage(
    {
      visible: true,
      sceneKey: `setup:${step.value}`,
      cameraMode,
      roles: rolesForStage(seatedRoles.value, studentContext.value.background),
      catalogRoles: catalog.value.roles,
      activeRoleId: step.value === 'student' ? seatedRoles.value[0]?.id : undefined,
      editable: step.value === 'teachers',
      condensedProgress: 0,
    },
    {
      onAddRole: addTeacher,
      onRemoveRole: removeTeacher,
      onSaveRole: handleSaveCustomRole,
      onSelectRole: (role) => {
        if (role.type === 'student') {
          step.value = 'student'
          return true
        }
        if (step.value === 'question' && role.type === 'teacher') {
          step.value = 'teachers'
          return true
        }
        return false
      },
    },
  )
}

function openCuratedReplay(item: ReplayCase) {
  const id = item.snapshots[0]?.id
  if (!id) return
  stopSpeech()
  const targetPath = `/interviews/replay/${id}`
  recordLastRoundtable(targetPath)
  void router.push({ name: 'interview', params: { mode: 'replay', id } })
}

function selectPersona(persona: StudentPersona) {
  expandedPersonaId.value = expandedPersonaId.value === persona.id ? '' : persona.id
  selectedPersonaId.value = persona.id
  applyPersonaToConfig(persona)
}

function applyPersonaToConfig(persona: StudentPersona) {
  config.value = {
    ...config.value,
    major: persona.major,
    grade: persona.grade,
    weeklyHours: persona.weeklyHours,
    courses: [...persona.courses],
    background: persona.background,
    constraints: [persona.riskFocus],
  }
}

function confirmPersona(persona?: StudentPersona) {
  const target = persona ?? STUDENT_PERSONAS.find((p) => p.id === selectedPersonaId.value) ?? STUDENT_PERSONAS[0]
  stopSpeech()
  customStudentMode.value = false
  selectedPersonaId.value = target.id
  applyPersonaToConfig(target)
  step.value = 'teachers'
}

function openCustomStudentInput() {
  stopSpeech()
  expandedPersonaId.value = ''
  customStudentMode.value = true
  recomputeStudentMatches(false, false)
}

function closeCustomStudentInput() {
  customStudentMode.value = false
  if (ttsState.speakingKey === 'custom-stu-preview') stopSpeech()
}

function confirmCustomStudent() {
  stopSpeech()
  if (!config.value.major.trim()) config.value.major = '本科在读'
  config.value.background = customBackground.value.trim() || customSelfIntroPreview.value
  config.value.courses = undefined
  config.value.constraints = undefined
  step.value = 'teachers'
}

function addTeacher(role: RoleSnapshot) {
  if (role.type !== 'teacher') return
  if (selectedTeacherIds.value.includes(role.id)) return
  if (selectedTeacherIds.value.length >= 5) {
    submitError.value = '圆桌最多邀请 5 位导师。'
    return
  }
  submitError.value = ''
  selectedTeacherIds.value = [...selectedTeacherIds.value, role.id]
}

function removeTeacher(role: RoleSnapshot) {
  selectedTeacherIds.value = selectedTeacherIds.value.filter((id) => id !== role.id)
}

function applyRecommendedLineup() {
  if (!recommendedLineup.value.roleIds.length) return
  submitError.value = ''
  selectedTeacherIds.value = [...recommendedLineup.value.roleIds]
}

function goToStep(target: SetupStep) {
  if (target === 'question' && !canProceedToQuestion.value) return
  stopSpeech()
  if (target !== 'teachers') handleTeacherDragState(false)
  submitError.value = ''
  step.value = target
}

function goToQuestionStep() {
  if (!canProceedToQuestion.value) return
  stopSpeech()
  handleTeacherDragState(false)
  submitError.value = ''
  step.value = 'question'
}

function pickSuggestedQuestion(q: string) {
  config.value.goal = q
  submitError.value = ''
}

function persistSessionTopology(sessionId: string, topology: OrchestratorTopology) {
  try {
    const raw = window.localStorage.getItem(SESSION_TOPOLOGY_KEY)
    const parsed = raw ? (JSON.parse(raw) as Record<string, unknown>) : {}
    const next = typeof parsed === 'object' && parsed && !Array.isArray(parsed) ? { ...parsed } : {}
    next[sessionId] = topology
    window.localStorage.setItem(SESSION_TOPOLOGY_KEY, JSON.stringify(next))
  } catch {
    // Ignore storage quota errors
  }
}

function collectRoleOverrides(): Record<string, Partial<Pick<RoleSnapshot, 'name' | 'expertise' | 'knowledgeBoundary'>>> {
  const overrides: Record<string, Partial<Pick<RoleSnapshot, 'name' | 'expertise' | 'knowledgeBoundary'>>> = {}
  for (const role of seatedRoles.value) {
    // The catalog reuses a single student seat. Keep its visible name in sync
    // with the selected profile when creating the transcript and project.
    const edited = customRoles.value[role.id] ?? (role.type === 'student' ? role : undefined)
    if (edited) {
      overrides[role.id] = {
        name: edited.name,
        expertise: edited.expertise,
        knowledgeBoundary: edited.knowledgeBoundary,
      }
    }
  }
  return overrides
}

async function startMeeting() {
  if (!canStartMeeting.value) return
  submitError.value = ''
  stopSpeech()
  const roleIds = seatedRoles.value.map((r) => r.id)
  const payloadConfig: InterviewConfig = {
    ...config.value,
    major: config.value.major.trim() || '本科在读',
    goal: config.value.goal.trim(),
    weeklyHours: Number(config.value.weeklyHours) || 8,
    maxTurns: Number(config.value.maxTurns) || 4,
    background: customStudentMode.value ? customBackground.value.trim() || undefined : config.value.background,
  }
  const errors = catalogErrors(catalog.value, payloadConfig, roleIds)
  if (Object.keys(errors).length) {
    submitError.value = Object.values(errors)[0]
    return
  }

  const roleOverrides = collectRoleOverrides()
  const hasOverrides = Object.keys(roleOverrides).length > 0

  submitting.value = true
  try {
    if (liveAvailable.value) {
      const chosenModel = activeModelMeta.value
      const livePayloadConfig: InterviewConfig = {
        ...payloadConfig,
        // Older servers reject optional model controls. Only send them when a model catalog was returned.
        ...(chosenModel ? {
          depth: selectedDepth.value,
          enableThinking: showThinkingSummary.value,
          modelProvider: chosenModel.provider || undefined,
        } : {}),
      }
      const created = await createLive({
        config: livePayloadConfig,
        roleIds,
        orchestratorEnabled: true,
        orchestratorTopology: selectedTopology.value,
      })
      if (hasOverrides) persistLiveRoleOverrides(created.id, roleOverrides)
      persistSessionTopology(created.id, selectedTopology.value)
      setThinkingSummaryPref(showThinkingSummary.value)
      setThinkingSummaryPref(showThinkingSummary.value, created.id)
      registerLiveProject(created)
      const targetPath = `/interviews/live/${created.id}`
      recordLastRoundtable(targetPath)
      await router.push({ name: 'interview', params: { mode: 'live', id: created.id } })
      return
    }
    const createdId = createLocalProject(
      payloadConfig,
      roleIds,
      undefined,
      hasOverrides ? roleOverrides : undefined,
      selectedTopology.value,
    )
    persistSessionTopology(createdId, selectedTopology.value)
    setThinkingSummaryPref(showThinkingSummary.value)
    setThinkingSummaryPref(showThinkingSummary.value, createdId)
    const targetPath = `/interviews/local/${createdId}`
    recordLastRoundtable(targetPath)
    await router.push({ name: 'interview', params: { mode: 'local', id: createdId } })
  } catch (err) {
    if (err instanceof LiveError && err.status >= 400 && err.status < 500) {
      submitError.value = err.message
    } else {
      const createdId = createLocalProject(
        payloadConfig,
        roleIds,
        undefined,
        hasOverrides ? roleOverrides : undefined,
        selectedTopology.value,
      )
      persistSessionTopology(createdId, selectedTopology.value)
      const targetPath = `/interviews/local/${createdId}`
      recordLastRoundtable(targetPath)
      await router.push({ name: 'interview', params: { mode: 'local', id: createdId } })
    }
  } finally {
    submitting.value = false
  }
}

function parseGradeNumber(gradeStr?: string | null): number | null {
  if (!gradeStr) return null
  const map: Record<string, number> = { 大一: 1, 大二: 2, 大三: 3, 大四: 4, 研一: 5 }
  return map[gradeStr] ?? null
}

function inferFromLepisText(text: string) {
  const gradeMatch = text.match(/大[一二三四]|研一/)
  if (gradeMatch) {
    const g = parseGradeNumber(gradeMatch[0])
    if (g) config.value.grade = g
  }
  const majorHit = MAJORS.find((m) => text.includes(m.slice(0, 2)))
  if (majorHit) config.value.major = majorHit
  const hourMatch = text.match(/(\d{1,2})\s*(?:小时|h)/i)
  if (hourMatch) {
    const h = Number(hourMatch[1])
    if (Number.isFinite(h) && h >= 2 && h <= 40) config.value.weeklyHours = h
  }
}

function consumePendingLepisPersona() {
  let draft: PendingLepisPersonaDraft | null = null
  try {
    const raw = window.localStorage.getItem(PENDING_LEPIS_PERSONA_KEY)
    if (raw) {
      draft = JSON.parse(raw) as PendingLepisPersonaDraft
      window.localStorage.removeItem(PENDING_LEPIS_PERSONA_KEY)
    }
  } catch {
    // Ignore invalid JSON
  }

  const queryId = typeof route.query.lepisPersona === 'string' ? route.query.lepisPersona.trim() : ''
  const queryName = typeof route.query.lepisName === 'string' ? route.query.lepisName.trim() : ''

  if (!draft && !queryId) return

  const name = draft?.syntheticName?.trim() || queryName || queryId || '参考画像'
  const cluster = draft?.clusterName?.trim() || ''
  const highlights = Array.isArray(draft?.highlights) ? draft.highlights.filter(Boolean) : []
  const speakingStyle = draft?.speakingStyle?.trim() || ''

  const summaryParts = [
    cluster ? `参考定位：${cluster}` : '',
    highlights.length ? `关键特征：${highlights.join('；')}` : '',
    speakingStyle ? `表达倾向：${speakingStyle}` : '',
  ].filter(Boolean)

  const combinedText = summaryParts.join('。') || `套用参考学生画像：${name}`
  inferFromLepisText(`${cluster} ${highlights.join(' ')}`)
  customBackground.value = combinedText
  config.value.background = combinedText
  customStudentMode.value = true
  step.value = 'student'
  appliedLepisBanner.value = { name, cluster, highlights: highlights.slice(0, 3) }
  recomputeStudentMatches(true, false)

  if (queryId || queryName) {
    void router.replace({ name: 'setup' })
  }
}

function hydrateFromServerProfile() {
  const data = serverModeState.profileData
  if (!data || !isServerAuthenticated.value) return
  const p = data.profile
  if (p.major) config.value.major = p.major
  const g = parseGradeNumber(p.grade)
  if (g) config.value.grade = g
  if (typeof p.weekly_hours === 'number' && p.weekly_hours > 0) {
    config.value.weeklyHours = p.weekly_hours
  }
  if (p.experience && !customBackground.value.trim()) {
    customBackground.value = p.experience
    config.value.background = p.experience
  }
  if (data.goal && !config.value.goal.trim()) {
    config.value.goal = data.goal
  }
  recomputeStudentMatches(false, false)
}

async function syncLiveModels() {
  if (!liveAvailable.value) {
    availableModels.value = []
    selectedModelId.value = ''
    return
  }
  try {
    const res = await listLiveModels()
    availableModels.value = res.models
    if (!selectedModelId.value || !res.models.some((m) => m.id === selectedModelId.value)) {
      selectedModelId.value = res.defaultModelId || res.models[0]?.id || ''
    }
  } catch {
    availableModels.value = []
  }
}

async function syncCatalogForMode() {
  let base = activeLiveBaseUrl()
  if (!base) {
    base = await probeLiveBaseUrl().catch(() => '')
  }
  if (!base) {
    catalog.value = defaultLocalCatalog
    liveAvailable.value = false
    availableModels.value = []
    livePersonaMatches.value = []
    liveTeacherRecs.value = []
    liveQuestions.value = []
    selectedTeacherIds.value = selectedTeacherIds.value.filter((id) =>
      defaultLocalCatalog.roles.some((r) => r.id === id),
    )
    syncStage()
    return
  }
  try {
    const liveCatalog = await getCatalog()
    catalog.value = liveCatalog
    liveAvailable.value = true
    selectedTeacherIds.value = selectedTeacherIds.value.filter((id) =>
      liveCatalog.roles.some((r) => r.id === id),
    )
    syncStage()
    void syncLiveModels()
    recomputeStudentMatches(false, false)
    if (step.value === 'teachers') scheduleRemoteTeacherRecs()
    if (step.value === 'question') scheduleRemoteQuestions(true)
  } catch {
    catalog.value = defaultLocalCatalog
    liveAvailable.value = false
    availableModels.value = []
    syncStage()
  }
}

watch([step, seatedRoles], syncStage, { deep: true, immediate: true })
watch(
  () => [step.value, studentContext.value.major, studentContext.value.grade, studentContext.value.weeklyHours, studentContext.value.background, studentContext.value.goal, liveAvailable.value],
  ([currentStep]) => {
    if (!liveAvailable.value) return
    if (currentStep === 'teachers') scheduleRemoteTeacherRecs()
    else if (currentStep === 'question') scheduleRemoteQuestions()
  },
)
watch(
  () => [customBackground.value, config.value.major, config.value.grade, config.value.weeklyHours],
  () => {
    if (customStudentMode.value) scheduleDebouncedMatch()
  },
)
watch(
  () => [serverModeState.mode, serverModeState.apiBaseUrl],
  () => {
    void syncCatalogForMode()
  },
)
watch(
  () => serverModeState.profileData,
  () => {
    hydrateFromServerProfile()
  },
)
watch(
  () => route.query.lepisPersona,
  (val) => {
    if (val) consumePendingLepisPersona()
  },
)

onMounted(async () => {
  resetHeaderState('')
  recomputeStudentMatches(false, false)
  syncStage()
  hydrateFromServerProfile()
  consumePendingLepisPersona()
  await syncCatalogForMode()
})

onUnmounted(() => {
  window.clearTimeout(matchDebounceTimer)
  window.clearTimeout(matchHintTimer)
  window.clearTimeout(roleNoticeTimer)
  window.clearTimeout(teacherRecTimer)
  window.clearTimeout(questionRecTimer)
  setDropzoneHighlight(false)
  stopSpeech()
})
</script>

<template>
  <Teleport to="body">
    <Transition name="fade-slide">
      <div
        v-if="step === 'teachers' && teacherDragging"
        class="sp-drag-drop-banner desktop-left-overlay"
        role="status"
        aria-live="polite"
      >
        <AppIcon :icon="Sparkles" />
        <span>松手邀请这位导师入席圆桌</span>
      </div>
    </Transition>
  </Teleport>

  <section ref="sheet" class="setup-guided-sheet liquid-glass-sheet sp-setup-sheet" :data-step="step">
    <!-- 3-Step Visual Progress Stepper -->
    <nav class="sp-stepper" aria-label="圆桌开场步骤">
      <button
        type="button"
        class="sp-step-pill"
        :class="{ 'is-active': step === 'student', 'is-done': step !== 'student' }"
        @click="goToStep('student')"
      >
        <span class="sp-step-num">1</span>
        <span>学生画像</span>
      </button>
      <span class="sp-step-sep" aria-hidden="true" />
      <button
        type="button"
        class="sp-step-pill"
        :class="{ 'is-active': step === 'teachers', 'is-done': step === 'question' }"
        @click="goToStep('teachers')"
      >
        <span class="sp-step-num">2</span>
        <span>邀请导师</span>
      </button>
      <span class="sp-step-sep" aria-hidden="true" />
      <button
        type="button"
        class="sp-step-pill"
        :class="{ 'is-active': step === 'question' }"
        :disabled="!canProceedToQuestion"
        @click="goToStep('question')"
      >
        <span class="sp-step-num">3</span>
        <span>议题与控场</span>
      </button>
    </nav>

    <!-- STEP 1: Student Persona + Smart Matching + Curated Deep Cases -->
    <template v-if="step === 'student'">
      <nav class="sp-cases-section" aria-label="精选案例回放">
        <span class="sp-cases-title"><AppIcon :icon="Play" />看案例</span>
        <button
          v-for="item in replayCases"
          :key="item.snapshots[0].id"
          type="button"
          class="sp-case-card"
          :aria-label="'回放' + item.title"
          :title="item.title"
          @click="openCuratedReplay(item)"
        >
          {{ item.tags?.[0] || item.title }}
        </button>
      </nav>

      <!-- Applied Reference Persona Toast Banner (from ServerModeDrawer) -->
      <Transition name="fade-slide">
        <div v-if="appliedLepisBanner" class="sp-applied-banner" role="status">
          <div class="sp-applied-copy">
            <div class="sp-applied-title-row">
              <AppIcon :icon="Sparkles" />
              <strong>已套用参考画像：{{ appliedLepisBanner.name }}</strong>
            </div>
            <p v-if="appliedLepisBanner.cluster" class="sp-applied-sub">
              {{ appliedLepisBanner.cluster }}
            </p>
          </div>
          <button
            type="button"
            class="sp-banner-close"
            aria-label="关闭参考画像提示"
            @click="appliedLepisBanner = null"
          >
            <AppIcon :icon="X" />
          </button>
        </div>
      </Transition>

      <div v-if="!customStudentMode" class="setup-sheet-head sp-step-head sp-persona-heading">
        <h1 class="setup-sheet-title">选择学生画像</h1>
        <button type="button" class="sp-recompute-btn sp-write-own" @click="openCustomStudentInput">
          <span>自己填写</span>
        </button>
        <button
          type="button"
          class="sp-recompute-btn"
          @click="recomputeStudentMatches(true, true)"
        >
          <AppIcon :icon="Refresh" />
          <span>重新匹配</span>
        </button>
      </div>

      <p v-if="matchRefreshedHint" class="sp-inline-ok" role="status">{{ matchRefreshedHint }}</p>

      <div class="student-grid-wrap sp-student-wrap">
        <p v-if="!customStudentMode" class="meta-text">推荐分仅用于排序，点开画像查看理由。</p>
        <StudentAccordion v-if="!customStudentMode"
          :personas="displayedPersonas"
          :active-id="expandedPersonaId"
          :similarity-map="personaSimilarity"
          :match-reasons-map="personaReasonsMap"
          @select="selectPersona"
          @confirm="confirmPersona"
        />

        <!-- Expanded Custom Student Persona Panel (with live self-intro & return button) -->
        <div v-if="customStudentMode" class="smooth-collapse is-open">
          <div class="smooth-collapse-inner">
            <div class="student-custom-expanded sp-custom-panel">
              <div class="sp-custom-panel-head">
                <span class="sp-custom-panel-title">自定义学生画像</span>
                <button
                  type="button"
                  class="sp-back-preset-btn"
                  @click="closeCustomStudentInput"
                >
                  <AppIcon :icon="ArrowLeft" />
                  <span>返回预设画像</span>
                </button>
              </div>

              <!-- Live First-Person Self-Introduction Preview -->
              <div class="sp-custom-intro-card">
                <div class="sp-custom-intro-head">
                  <span class="sp-intro-kicker">我的自述</span>
                  <button
                    v-if="ttsState.supported"
                    type="button"
                    class="sp-mini-tts-btn"
                    :class="{ 'is-speaking': isSpeakingCustomPreview }"
                    @click="handleSpeakCustomIntro"
                  >
                    <AppIcon :icon="isSpeakingCustomPreview ? Stop : VolumeUp" />
                    <span>{{ isSpeakingCustomPreview ? '停止' : '试听自述' }}</span>
                  </button>
                </div>
                <p class="sp-custom-intro-text">「{{ customSelfIntroPreview }}」</p>
                <div v-if="topMatchedPersona" class="sp-custom-top-match">
                  <AppIcon :icon="Sparkles" />
                  <span>
                    实时最相似预设：<strong>{{ topMatchedPersona.name }}</strong>
                    （推荐分 {{ personaSimilarity[topMatchedPersona.id] ?? 0 }}）
                  </span>
                </div>
              </div>

              <div>
                <LiquidComposer
                  v-model="customBackground"
                  placeholder="补充课程、项目经历或具体困惑（选填）"
                  submit-aria-label="确认自定义画像并进入选导师"
                  :allow-empty-submit="true"
                  :rows="2"
                  @submit="confirmCustomStudent"
                >
                  <template #left>
                    <SelectMenu id="student-major" v-model="config.major" label="专业" :options="majorOptions" />
                    <SelectMenu id="student-grade" v-model="config.grade" label="年级" :options="GRADE_OPTIONS" />
                    <SelectMenu id="student-hours" v-model="config.weeklyHours" label="每周投入时间" :options="hourOptions" />
                  </template>
                </LiquidComposer>
              </div>
            </div>
          </div>
        </div>
      </div>
    </template>

    <!-- STEP 2: Invite Teachers + One-Click Recommended Lineup + Coverage & Clash Preview -->
    <template v-else-if="step === 'teachers'">
      <div class="setup-step-bar sp-step2-bar">
        <button type="button" class="text-action-btn" @click="goToStep('student')">
          <AppIcon :icon="ArrowLeft" />
          <span>重选画像</span>
        </button>
        <span class="setup-step-count">
          已入席 <strong>{{ selectedTeachers.length }}</strong> / 5 位导师
        </span>
      </div>

      <p class="meta-text">按议题与专长、已有经历和时间约束排序。推荐分不代表成功率。</p>
      <TeacherPickerStrip
        :teachers="rankedTeachers"
        :selected-role-ids="selectedTeacherIds"
        @add="addTeacher"
        @remove="removeTeacher"
        @drag-state="handleTeacherDragState"
      />

      <!-- One-Click Recommended Complementary Lineup -->
      <div v-if="recommendedLineup.roleIds.length" class="sp-lineup-card">
        <div class="sp-lineup-copy">
          <div class="sp-lineup-head">
            <AppIcon :icon="Sparkles" />
            <strong>智能互补阵容推荐</strong>
          </div>
          <p class="sp-lineup-summary">{{ recommendedLineup.summary }}</p>
        </div>
        <button
          type="button"
          class="sp-lineup-btn"
          :class="{ 'is-applied': isUsingRecommendedLineup }"
          @click="applyRecommendedLineup"
        >
          <AppIcon :icon="isUsingRecommendedLineup ? Check : Users" />
          <span>{{ isUsingRecommendedLineup ? '已采用推荐互补阵容' : '一键邀请推荐互补阵容' }}</span>
        </button>
      </div>

      <!-- Coverage Dimensions & Viewpoint Collision Preview -->
      <div class="sp-coverage-box">
        <div class="sp-coverage-head">
          <AppIcon :icon="Layers" />
          <span>{{ selectedTeachers.length ? '当前阵容覆盖与观点碰撞预告' : '推荐阵容覆盖维度预览' }}</span>
        </div>
        <div v-if="activeCoverageDimensions.length" class="sp-coverage-pills">
          <span v-for="dim in activeCoverageDimensions" :key="dim" class="sp-coverage-pill">
            {{ dim }}
          </span>
        </div>
        <p v-if="activeConflictHint" class="sp-conflict-hint">{{ activeConflictHint }}</p>
      </div>

      <!-- Seated Teachers Chips with Individual Theme Color, Edit & Remove -->
      <div v-if="selectedTeachers.length" class="sp-seated-section">
        <span class="sp-seated-kicker">已入席导师（可点笔图标自定义本场称呼与专长）</span>
        <div class="seated-teacher-chips sp-seated-chips">
          <div
            v-for="teacher in selectedTeachers"
            :key="teacher.id"
            class="seated-chip sp-seated-chip"
            :style="{ borderColor: getRoleTheme(teacher.id, teacher.name, teacher.expertise).border }"
          >
            <span
              class="sp-seated-dot"
              :style="{ background: getRoleTheme(teacher.id, teacher.name, teacher.expertise).accent }"
              aria-hidden="true"
            />
            <img
              v-if="avatarImage(teacher)"
              :src="avatarImage(teacher)"
              :alt="teacher.name"
              class="avatar-img avatar-xs"
            />
            <div class="sp-seated-text">
              <span class="sp-seated-name">{{ shortRoleName(teacher.name) }}</span>
              <span class="sp-seated-stance">
                {{ getRoleTheme(teacher.id, teacher.name, teacher.expertise).stanceTag }}
                <template v-if="customRoles[teacher.id]"> · 已自定义</template>
              </span>
            </div>
            <button
              type="button"
              class="sp-chip-action"
              :aria-label="`自定义${teacher.name}的称呼与专长`"
              title="自定义称呼与专长"
              @click="openEditTeacher(teacher)"
            >
              <AppIcon :icon="Pen" />
            </button>
            <button
              type="button"
              class="sp-chip-action is-remove"
              :aria-label="`移除${teacher.name}`"
              title="移出圆桌"
              @click="removeTeacher(teacher)"
            >
              <AppIcon :icon="X" />
            </button>
          </div>
        </div>
      </div>

      <p v-else class="sp-empty-seat-tip">
        可直接邀请推荐阵容，也可以点选导师或把头像拖到圆桌上。
      </p>

      <p v-if="roleEditNotice" class="sp-inline-ok" role="status">{{ roleEditNotice }}</p>
      <p v-if="submitError" class="status-text status-error">{{ submitError }}</p>

      <button
        type="button"
        class="btn btn-primary setup-full-btn"
        :disabled="!canProceedToQuestion"
        @click="goToQuestionStep"
      >
        <span>下一步：设定议题与圆桌控场</span>
        <AppIcon :icon="ArrowRight" />
      </button>
    </template>

    <!-- STEP 3: Ask Question + Persona-Based Roundtable Control Presets -->
    <template v-else>
      <div class="setup-sheet-head sp-step-head">
        <div class="sp-step-head-copy">
          <h1 class="setup-sheet-title">你想向导师团提出什么问题？</h1>
          <p class="sp-step-subtitle">选定讨论深度与圆桌调度方式，开启多视角碰撞</p>
        </div>
        <button
          type="button"
          class="sp-recompute-btn"
          aria-label="换一批推荐问题"
          @click="rotateRecommendedQuestions"
        >
          <AppIcon :icon="Refresh" />
          <span>{{ loadingRemoteQuestions ? '生成中…' : '换一批' }}</span>
        </button>
      </div>

      <!-- Compact Pre-Flight Roster Summary -->
      <div class="sp-roster-summary">
        <div class="sp-roster-avatars">
          <span
            v-for="role in selectedTeachers"
            :key="role.id"
            class="sp-roster-tag"
            :style="{ borderColor: getRoleTheme(role.id, role.name, role.expertise).border }"
          >
            <span
              class="sp-seated-dot"
              :style="{ background: getRoleTheme(role.id, role.name, role.expertise).accent }"
              aria-hidden="true"
            />
            <span>{{ shortRoleName(role.name) }}</span>
          </span>
        </div>
        <button type="button" class="sp-roster-edit-btn" @click="goToStep('teachers')">
          <AppIcon :icon="ArrowLeft" />
          <span>调整导师 ({{ selectedTeachers.length }})</span>
        </button>
      </div>

      <div class="suggested-questions">
        <button
          v-for="q in recommendedQuestions"
          :key="q"
          type="button"
          v-press
          class="suggested-question-pill liquid-glass"
          :class="{ 'is-picked': config.goal === q }"
          :disabled="submitting"
          @click="pickSuggestedQuestion(q)"
        >
          {{ q }}
        </button>
      </div>

      <!-- Persona-Based Roundtable Control Strategy Panel -->
      <div class="sp-control-panel" aria-label="圆桌控场策略设置">
        <div class="sp-control-head">
          <AppIcon :icon="Sliders" />
          <span>圆桌控场策略</span>
        </div>

        <div class="sp-control-group">
          <span class="sp-control-label">讨论深度（三档轮次预算）</span>
          <div class="sp-depth-segmented" role="radiogroup" aria-label="圆桌讨论深度">
            <button
              v-for="opt in DEPTH_OPTIONS"
              :key="opt.key"
              type="button"
              role="radio"
              class="sp-depth-btn"
              :class="{ 'is-active': selectedDepth === opt.key }"
              :aria-checked="selectedDepth === opt.key"
              @click="selectDepth(opt)"
            >
              <strong>{{ opt.title }}</strong>
              <span>{{ opt.subtitle }}</span>
            </button>
          </div>
        </div>

        <div v-if="liveAvailable && availableModels.length" class="sp-control-group">
          <span class="sp-control-label">推理模型</span>
          <div class="sp-model-pills" role="radiogroup" aria-label="推理模型选择">
            <button
              v-for="model in availableModels"
              :key="model.id"
              type="button"
              role="radio"
              class="sp-model-pill"
              :class="{ 'is-active': selectedModelId === model.id }"
              :aria-checked="selectedModelId === model.id"
              @click="selectedModelId = model.id"
            >
              <span class="sp-model-pill-name">{{ model.label }}</span>
              <span v-if="model.isDefault" class="sp-model-default-tag">默认</span>
            </button>
          </div>
        </div>

        <div class="sp-control-group">
          <div class="sp-thinking-row">
            <div class="sp-thinking-copy">
              <span class="sp-control-label">显示思考摘要</span>
              <span class="sp-thinking-desc">开启后在对话流与控场台展开导师调度依据与思考摘要</span>
            </div>
            <button
              type="button"
              role="switch"
              class="sp-switch-btn"
              :class="{ 'is-on': showThinkingSummary }"
              :aria-checked="showThinkingSummary"
              aria-label="显示思考摘要"
              @click="toggleThinkingSummary"
            >
              <span class="sp-switch-thumb" aria-hidden="true" />
            </button>
          </div>
        </div>

        <div class="sp-control-group">
          <span class="sp-control-label">圆桌调度模式</span>
          <p v-if="!liveAvailable" class="sp-step-subtitle">本地按画像规则模拟选人和接续。连接服务后可使用模型编排。</p>
          <div class="sp-topology-grid" role="radiogroup" aria-label="圆桌发言调度模式">
            <button
              v-for="item in TOPOLOGY_OPTIONS"
              :key="item.value"
              type="button"
              role="radio"
              class="sp-topology-card"
              :class="{ 'is-active': selectedTopology === item.value }"
              :aria-checked="selectedTopology === item.value"
              @click="selectedTopology = item.value"
            >
              <span class="sp-topology-title">{{ item.title }}</span>
              <span class="sp-topology-desc">{{ item.desc }}</span>
            </button>
          </div>
        </div>
      </div>

      <LiquidComposer
        v-model="config.goal"
        :prompts="recommendedQuestions"
        placeholder="输入你想讨论的核心问题，或点击上方推荐议题…"
        submit-aria-label="开启圆桌讨论"
        :disabled="!canStartMeeting"
        :busy="submitting"
        :rows="2"
        @submit="startMeeting"
      >
        <template #left>
          <span class="sp-launch-summary-chip">
            {{ activeDepthMeta.title }} {{ config.maxTurns }} 轮 · {{ liveAvailable && activeModelMeta ? activeModelMeta.label : activeTopologyMeta.title }}
          </span>
        </template>
      </LiquidComposer>

      <p v-if="goalTooShort" class="sp-inline-warn" role="status">请至少输入 2 个字描述你想讨论的问题。</p>
      <p v-if="submitError" class="status-text status-error">{{ submitError }}</p>
    </template>
  </section>

  <ParticipantEditDialog ref="participantEditDialog" @save="handleSaveCustomRole" />
</template>
