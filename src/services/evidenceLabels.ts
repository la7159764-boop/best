import type { Evidence } from '../domain/interview'

// Availability grants access. It does not certify authorship or entailment.
export function evidenceLabel(item: Evidence) {
  if (item.status === 'restricted') return '授权受限'
  if (item.status === 'pending') return '待核验'
  if (item.provenance === 'student') return '学生自述'
  if (item.provenance === 'example') return '演示材料'
  if (item.provenance === 'retrieved') return '检索资料'
  return '来源待核验'
}

export function excerptLabel(item: Evidence) {
  if (item.provenance === 'student') return '学生原话 · 仅说明个人条件'
  if (item.provenance === 'example') return '演示摘要 · 非官方原文'
  if (item.provenance === 'retrieved') return '检索片段 · 请对照来源核实'
  return '资料摘要 · 待核验'
}
