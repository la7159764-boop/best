/** Recognize explicit, factual changes to weekly availability. Keep backend weekly_budget.py in sync. */

const NUM = '(?:[0-9]+(?:\\.[0-9]+)?|[零一二两三四五六七八九十]{1,3}|半)'
const HOURS = `(${NUM})\\s*(?:个)?(?:小时|[hH](?![A-Za-z]))(半)?`
const PREFIX =
  '(?:每周|一周|一星期|每星期|本周|这周|周预算|目前|现在|改为|改成|降到|减少到|缩到|只剩|仅剩)' +
  '(?:可用|只能|只剩|只有|仅有|最多|大约|可以|能|投入|安排|时间|预算|改为|改成|降到|剩下|还剩|有|留出|约|为|是|共|用|：|:|\\s)*'

// Captures: 1/2/3 = number of evenings, duration and half-hour suffix; 4/5 = weekly total.
const BUDGET = new RegExp(
  `${PREFIX}(?:工作日|周中|周末)?(${NUM})个?晚上[，, ]*(?:各|每晚|每个晚上)\\s*${HOURS}|${PREFIX}${HOURS}`,
  'g',
)

const DIGITS = '零一二三四五六七八九'
const SENTENCE_SPLIT = /[。；;！？!?\n]/
const HYPOTHETICAL_SPLIT = /如果|假如|假设|倘若|要是/
const PAST_OR_NEGATED = /原来|以前|之前|过去|原本|曾经|并非|不是/
const CURRENT_OVERRIDE = /现在|目前|改为|改成|降到|只剩/

function parseNumber(raw: string): number {
  if (!raw) return -1
  if (raw === '半') return 0.5
  if (/^[0-9]/.test(raw)) {
    const value = Number(raw)
    return Number.isFinite(value) ? value : -1
  }
  const normalized = raw.replace(/两/g, '二')
  if (normalized.includes('十')) {
    if (normalized.indexOf('十') !== normalized.lastIndexOf('十')) return -1
    const [tens, ones] = normalized.split('十')
    if (tens.length > 1 || ones.length > 1) return -1
    const tensVal = tens ? DIGITS.indexOf(tens) : 1
    const onesVal = ones ? DIGITS.indexOf(ones) : 0
    if (tensVal < 0 || onesVal < 0) return -1
    return tensVal * 10 + onesVal
  }
  return normalized.length === 1 ? DIGITS.indexOf(normalized) : -1
}

/** Return the last valid weekly total in [0, 40]. Zero suspends planning; null retains prior state. */
export function parseWeeklyHours(text: string): number | null {
  let result: number | null = null
  for (const sentence of text.split(SENTENCE_SPLIT)) {
    // A hypothetical should not discard a preceding factual clause.
    const fact = sentence.split(HYPOTHETICAL_SPLIT, 1)[0] ?? ''
    for (const match of fact.matchAll(BUDGET)) {
      const start = match.index ?? 0
      const clausePrefix = fact.slice(0, start).split(/[,，]/).at(-1) ?? ''
      if (PAST_OR_NEGATED.test(clausePrefix) && !CURRENT_OVERRIDE.test(match[0])) {
        continue
      }
      const [, nights, hours, half, total, extra] = match
      const count = nights ? parseNumber(nights) : 1
      const base = parseNumber(hours || total || '')
      if (base < 0) continue
      const duration = base + (half || extra ? 0.5 : 0)
      const weekly = duration * count
      if (count >= 1 && count <= 7 && Number.isInteger(count) && weekly >= 0 && weekly <= 40) {
        result = weekly
      }
    }
  }
  return result
}

export const parseHours = parseWeeklyHours
