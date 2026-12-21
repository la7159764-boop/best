import type { RoleSnapshot } from '../domain/interview'
import { STUDENT_PERSONAS } from './personas'

const studentAliases = new Map([
  ['stu-research', 'stu-paper-start'],
  ['stu-engineer', 'stu-research-eng'],
  ['stu-postgrad', 'stu-postgrad-intern'],
  ['stu-career', 'stu-job-sprint'],
  ['stu-cross', 'stu-cross-ai'],
  ['stu-freshman', 'stu-freshman-explore'],
])

// LEPIS reference students arrive in setup as “姓名 · 参考” on the shared student seat.
const studentsByName = new Map<string, string>([
  ...STUDENT_PERSONAS.map(p => [p.name, studentAliases.get(p.id) ?? p.id] as const),
  ['林晨', 'STU0-01'],
  ['苏念', 'STU0-02'],
  ['周明远', 'STU0-03'],
  ['陈思语', 'STU0-04'],
  ['陆景行', 'STU0-05'],
  ['许嘉禾', 'STU0-06'],
  ['沈知夏', 'STU1-01'],
  ['顾清扬', 'STU1-02'],
])
const studentKeys = [...studentsByName.values()]

// Older saved sessions and local catalog presets use the same seat ID but different profile text.
const studentsByBackground = new Map<string, string>([
  ['课内绩点中等偏上，有小型全栈课程项目经验，尚未接触论文复现。', 'stu-research-eng'],
  ['绩点排名前 15%，有一段院级竞赛经历，面临夏令营材料与大厂暑期面试撞期。', 'stu-postgrad-intern'],
  ['具备基础 Python 能力与业务分析思维，但缺少系统底层与算法工程背景。', 'stu-cross-ai'],
  ['课内绩点排名前 22%，做过课内全栈项目但尚未读过顶会论文，缺公开开源履历。', 'stu-research-eng'],
  ['绩点排名前 12%，有院级竞赛经历但缺少一作论文，夏令营与暑期实习面试撞期。', 'stu-postgrad-intern'],
  ['具备基础 Python 与业务分析能力，但缺少数据结构与系统工程背景，容易信息焦虑。', 'stu-cross-ai'],
  ...STUDENT_PERSONAS.map(p => [p.background, studentAliases.get(p.id) ?? p.id] as const),
])

const teacherKeys = [
  'teacher-research', 'teacher-engineering', 'teacher-postgrad', 'teacher-career',
  'T01_positioning', 'T02_recommendation', 'T03_exam', 'T04_cross', 'T05_research',
  'T06_interview', 'T07_advisor', 'T08_phd', 'T09_career', 'T10_wellbeing',
  'AcademicPositioningAgent', 'PathwayStrategyAgent', 'CompetencyCoachingAgent', 'TopicSupervisorAgent',
  'TCH0-01', 'TCH1-01', 'TCH2-01', 'TCH3-01', 'TCH3-02',
]
const teacherAliases = new Map([
  ['res', 'teacher-research'],
  ['eng', 'teacher-engineering'],
  ['teacher-mentor', 'TopicSupervisorAgent'],
  ['T08_language', 'teacher-postgrad'],
  ['ApplicationProgressAgent', 'TopicSupervisorAgent'],
  ['PreparationAdvisorAgent', 'T03_exam'],
  ['ResearchReviewAgent', 'T05_research'],
])
const sharedStudentIds = new Set(['stu', 'stu-default', 'stu-preview', 'student'])

// Keep custom IDs stable across edits, reordering and reloads. Only local keys enter file paths.
function resolveKey(id: string, keys: string[]): string {
  if (keys.includes(id)) return id
  let hash = 0
  for (let i = 0; i < id.length; i++) hash = (Math.imul(hash, 31) + id.charCodeAt(i)) >>> 0
  return keys[hash % keys.length]
}

function knownStudent(id: string): string | undefined {
  return studentAliases.get(id) ?? (studentKeys.includes(id) ? id : undefined)
}

export function studentForBackground(background?: string): string | undefined {
  const text = background?.trim()
  if (!text) return
  const reference = text.match(/^套用参考学生画像：(.+)$/)?.[1]
  if (reference) return studentsByName.get(reference) ?? knownStudent(reference)
  return studentsByBackground.get(text)
}

type PortraitRole = Pick<RoleSnapshot, 'id' | 'type'> & Partial<RoleSnapshot> & { campusPersonaId?: string }

function resolvePortrait(role: PortraitRole, background?: string): string {
  const id = role.id.trim()
  if (role.type === 'teacher') return resolveKey(teacherAliases.get(id) ?? id, teacherKeys)

  // Session snapshots can share stu-default even when their student profiles differ.
  const name = role.name?.split('·', 1)[0].trim() ?? ''
  return knownStudent(id)
    ?? studentForBackground(background)
    ?? knownStudent(role.campusPersonaId ?? '')
    ?? studentForBackground(role.knowledgeBoundary)
    ?? studentsByName.get(name)
    ?? (sharedStudentIds.has(id) ? 'stu-research-eng' : resolveKey(id, studentKeys))
}

export function portraitKey(role: RoleSnapshot): string {
  return resolvePortrait(role)
}

function portraitUrl(key: string) {
  return `${import.meta.env.BASE_URL}portraits/${key}.webp`
}

export function portraitForId(id: string, type: RoleSnapshot['type']): string {
  return portraitUrl(resolvePortrait({ id, type }))
}

export const STUDENT_PORTRAITS = STUDENT_PERSONAS.map(p => portraitForId(p.id, 'student'))

export function studentPersonaAvatar(idOrIndex: string | number): string {
  if (typeof idOrIndex === 'string') return portraitForId(idOrIndex, 'student')
  const count = STUDENT_PORTRAITS.length
  return STUDENT_PORTRAITS[((idOrIndex % count) + count) % count] ?? STUDENT_PORTRAITS[0]
}

export function avatarImage(role: RoleSnapshot | undefined, background?: string) {
  return role ? portraitUrl(resolvePortrait(role, background)) : undefined
}
