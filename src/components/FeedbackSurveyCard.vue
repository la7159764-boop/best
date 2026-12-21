<script setup lang="ts">
import { computed, reactive, ref, watch } from 'vue'
import { CheckCircle, Download, Edit, Search, Star, ThumbsUp, Trash2 } from 'reicon-vue'
import type { RoleSnapshot, Turn } from '../domain/interview'
import {
  createEmptyRatings,
  deleteSessionFeedback,
  exportFeedbackReport,
  FEEDBACK_DIMENSIONS,
  FEEDBACK_PRESET_TAGS,
  feedbackState,
  getFeedbackSummaryStats,
  getSessionFeedback,
  isRatingsComplete,
  saveSessionFeedback,
  validRating,
  type FeedbackRatings,
  type SessionFeedback,
} from '../services/feedback'
import { getRoleTheme } from '../services/roleTheme'
import AppIcon from './AppIcon.vue'
import '../styles/result-rag.css'

const props = withDefaults(defineProps<{
  sessionKey: string
  mode: 'live' | 'replay' | 'local'
  projectTitle: string
  turns?: Turn[]
  roles?: RoleSnapshot[]
}>(), {
  turns: () => [],
  roles: () => [],
})

const emit = defineEmits<{
  submitted: [feedback: SessionFeedback]
  deleted: [sessionKey: string]
}>()

const SHORT_LABELS: Record<keyof FeedbackRatings, string> = {
  personaAccuracy: '画像还原',
  matchQuality: '推荐匹配',
  contentDepth: '内容深度',
  roleDistinctness: '角色区分',
  evidenceTrust: '依据可信',
}

const ratings = reactive<FeedbackRatings>(createEmptyRatings())

const hoverRatings = reactive<Partial<Record<keyof FeedbackRatings, number>>>({})
const selectedTags = ref<string[]>([])
const comment = ref('')
const isEditing = ref(true)
const exportNotice = ref('')
const exportDeidentified = ref(true)
const exportScopeAll = ref(false)

const savedRecord = computed<SessionFeedback | undefined>(() =>
  feedbackState.bySession[props.sessionKey],
)

const hasSubmitted = computed(() =>
  Boolean(savedRecord.value?.submittedAt && isRatingsComplete(savedRecord.value.ratings)),
)
const showReceipt = computed(() => hasSubmitted.value && !isEditing.value)

const summaryStats = computed(() => {
  void Object.keys(feedbackState.bySession).length
  return getFeedbackSummaryStats()
})

const roleMap = computed(() => new Map(props.roles.map((r) => [r.id, r])))
const turnMap = computed(() => new Map(props.turns.map((t) => [t.id, t])))

function mapReactionTurns(ids: string[]) {
  return ids.map((turnId) => {
    const turn = turnMap.value.get(turnId)
    const role = turn ? roleMap.value.get(turn.roleId) : undefined
    const shortName = (role?.name || '导师').split('·')[0]?.trim() || '导师'
    const theme = getRoleTheme(role?.id || '', role?.name, role?.expertise)
    return {
      turnId,
      speaker: shortName,
      round: turn ? (turn.round ?? turn.seq) : 0,
      accent: theme.accent,
    }
  })
}

const helpfulHighlights = computed(() => mapReactionTurns(savedRecord.value?.helpfulTurnIds ?? []))
const digDeeperHighlights = computed(() => mapReactionTurns(savedRecord.value?.digDeeperTurnIds ?? []))

const answeredCount = computed(() =>
  FEEDBACK_DIMENSIONS.filter((dim) => validRating(ratings[dim.key])).length,
)
const isComplete = computed(() => answeredCount.value === FEEDBACK_DIMENSIONS.length)

const currentAverage = computed(() => {
  if (showReceipt.value && savedRecord.value && isRatingsComplete(savedRecord.value.ratings)) {
    const sum = FEEDBACK_DIMENSIONS.reduce((acc, dim) => acc + savedRecord.value!.ratings[dim.key], 0)
    return (sum / FEEDBACK_DIMENSIONS.length).toFixed(1)
  }
  if (!isComplete.value) return `${answeredCount.value}/5`
  const sum = FEEDBACK_DIMENSIONS.reduce((acc, dim) => acc + ratings[dim.key], 0)
  return (sum / FEEDBACK_DIMENSIONS.length).toFixed(1)
})

function resetDraftForm() {
  const empty = createEmptyRatings()
  ratings.personaAccuracy = empty.personaAccuracy
  ratings.matchQuality = empty.matchQuality
  ratings.contentDepth = empty.contentDepth
  ratings.roleDistinctness = empty.roleDistinctness
  ratings.evidenceTrust = empty.evidenceTrust
  selectedTags.value = []
  comment.value = ''
}

function hydrateFromSaved(keepNotice = false) {
  const existing = getSessionFeedback(props.sessionKey)
  if (!keepNotice) exportNotice.value = ''
  if (existing && existing.submittedAt && isRatingsComplete(existing.ratings)) {
    ratings.personaAccuracy = existing.ratings.personaAccuracy
    ratings.matchQuality = existing.ratings.matchQuality
    ratings.contentDepth = existing.ratings.contentDepth
    ratings.roleDistinctness = existing.ratings.roleDistinctness
    ratings.evidenceTrust = existing.ratings.evidenceTrust
    selectedTags.value = [...existing.tags]
    comment.value = existing.comment
    isEditing.value = false
  } else {
    resetDraftForm()
    isEditing.value = true
  }
}

watch(() => props.sessionKey, () => hydrateFromSaved(false), { immediate: true })
watch(
  () => savedRecord.value?.submittedAt,
  (stamp, previous) => {
    if (!stamp && previous) {
      hydrateFromSaved(true)
    } else if (stamp && stamp !== previous && !isEditing.value) {
      hydrateFromSaved(false)
    }
  },
)

function setDimensionRating(key: keyof FeedbackRatings, value: number) {
  ratings[key] = value
}

function displayedScore(key: keyof FeedbackRatings): number {
  return hoverRatings[key] ?? ratings[key]
}

function toggleTag(tag: string) {
  selectedTags.value = selectedTags.value.includes(tag)
    ? selectedTags.value.filter((t) => t !== tag)
    : [...selectedTags.value, tag]
}

function handleSubmit() {
  if (!isComplete.value) return
  const saved = saveSessionFeedback({
    sessionKey: props.sessionKey,
    mode: props.mode,
    projectTitle: props.projectTitle,
    ratings: { ...ratings },
    tags: [...selectedTags.value],
    comment: comment.value,
  })
  isEditing.value = false
  exportNotice.value = ''
  emit('submitted', saved)
}

function startEdit() {
  const existing = savedRecord.value
  if (existing && isRatingsComplete(existing.ratings)) {
    ratings.personaAccuracy = existing.ratings.personaAccuracy
    ratings.matchQuality = existing.ratings.matchQuality
    ratings.contentDepth = existing.ratings.contentDepth
    ratings.roleDistinctness = existing.ratings.roleDistinctness
    ratings.evidenceTrust = existing.ratings.evidenceTrust
    selectedTags.value = [...existing.tags]
    comment.value = existing.comment
  }
  exportNotice.value = ''
  isEditing.value = true
}

function handleExportSummary() {
  exportFeedbackReport({
    sessionKey: exportScopeAll.value ? undefined : props.sessionKey,
    deidentify: exportDeidentified.value,
  })
  const scopeText = exportScopeAll.value ? '本机汇总' : '本场反馈'
  const idText = exportDeidentified.value ? '去标识' : '含项目与评语'
  exportNotice.value = `已导出${scopeText}（${idText} JSON）`
}

function handleDeleteSession() {
  const removed = deleteSessionFeedback(props.sessionKey)
  resetDraftForm()
  isEditing.value = true
  exportNotice.value = removed ? '已删除本场反馈记录' : ''
  if (removed) emit('deleted', props.sessionKey)
}
</script>

<template>
  <section class="feedback-card liquid-glass" aria-labelledby="feedback-survey-heading">
    <header class="feedback-head">
      <h2 id="feedback-survey-heading" class="feedback-title">
        {{ showReceipt ? '评测回执' : '体验评分' }}
      </h2>
      <div class="feedback-score-inline" aria-label="综合评分">
        <AppIcon :icon="Star" />
        <strong>{{ currentAverage }}</strong>
      </div>
    </header>

    <p class="feedback-consent-note">
      评分仅保存在当前设备，不会自动上传或用于训练；导出前请确认已获得本人同意。
    </p>

    <!-- Micro-feedback captured during the conversation -->
    <div v-if="helpfulHighlights.length || digDeeperHighlights.length" class="feedback-micro-chips">
      <span v-for="item in helpfulHighlights" :key="`help-${item.turnId}`" class="feedback-micro-chip">
        <AppIcon :icon="ThumbsUp" />
        <span>{{ item.speaker }}<template v-if="item.round"> #{{ item.round }}</template></span>
      </span>
      <span v-for="item in digDeeperHighlights" :key="`deep-${item.turnId}`" class="feedback-micro-chip">
        <AppIcon :icon="Search" />
        <span>{{ item.speaker }}<template v-if="item.round"> #{{ item.round }}</template></span>
      </span>
    </div>

    <!-- SUBMITTED RECEIPT -->
    <div v-if="showReceipt && savedRecord" class="feedback-receipt-grid">
      <ul class="feedback-meter-list">
        <li v-for="dim in FEEDBACK_DIMENSIONS" :key="dim.key" class="feedback-meter-row">
          <div class="feedback-meter-head">
            <span>{{ SHORT_LABELS[dim.key] }}</span>
            <strong>{{ savedRecord.ratings[dim.key] }}.0</strong>
          </div>
          <div class="feedback-meter-track" role="progressbar" :aria-valuenow="savedRecord.ratings[dim.key]" aria-valuemin="1" aria-valuemax="5">
            <div class="feedback-meter-fill" :style="{ width: `${(savedRecord.ratings[dim.key] / 5) * 100}%` }" />
          </div>
        </li>
      </ul>

      <div v-if="savedRecord.tags.length" class="feedback-receipt-tags">
        <span v-for="tag in savedRecord.tags" :key="tag" class="feedback-receipt-tag">{{ tag }}</span>
      </div>

      <p v-if="savedRecord.comment" class="feedback-receipt-comment">“{{ savedRecord.comment }}”</p>

      <div class="feedback-stats-kpis">
        <div class="feedback-kpi">
          <strong>{{ summaryStats.totalSubmissions }}</strong>
          <span>已评场次</span>
        </div>
        <div class="feedback-kpi">
          <strong>{{ summaryStats.overallAverage.toFixed(1) }}</strong>
          <span>综合均分</span>
        </div>
        <div class="feedback-kpi">
          <strong>{{ summaryStats.totalHelpfulTurns + summaryStats.totalDigDeeperTurns }}</strong>
          <span>观点标注</span>
        </div>
      </div>

      <div class="feedback-export-controls" role="group" aria-label="导出范围与脱敏设置">
        <label class="feedback-export-option">
          <input v-model="exportDeidentified" type="checkbox" />
          <span>去标识导出（隐藏项目名、评语与发言 ID）</span>
        </label>
        <label class="feedback-export-option">
          <input v-model="exportScopeAll" type="checkbox" />
          <span>包含本机全部场次（默认仅导出本场）</span>
        </label>
      </div>

      <div class="feedback-receipt-actions">
        <button type="button" class="report-btn is-secondary" @click="startEdit">
          <AppIcon :icon="Edit" />
          <span>修改</span>
        </button>
        <button type="button" class="report-btn is-secondary" @click="handleExportSummary">
          <AppIcon :icon="Download" />
          <span>{{ exportScopeAll ? '导出汇总' : '导出本场' }}</span>
        </button>
        <button type="button" class="report-btn is-secondary is-danger" @click="handleDeleteSession">
          <AppIcon :icon="Trash2" />
          <span>删除本场反馈</span>
        </button>
      </div>

      <p v-if="exportNotice" class="feedback-notice" role="status">{{ exportNotice }}</p>
    </div>

    <!-- COMPACT SIGNIFIER-DRIVEN SURVEY FORM -->
    <form v-else class="feedback-form" @submit.prevent="handleSubmit">
      <div class="feedback-dimensions-grid">
        <div v-for="dim in FEEDBACK_DIMENSIONS" :key="dim.key" class="feedback-dim-row">
          <span class="feedback-dim-label">{{ SHORT_LABELS[dim.key] }}</span>
          <div
            class="feedback-stars"
            role="radiogroup"
            :aria-label="SHORT_LABELS[dim.key]"
            @mouseleave="hoverRatings[dim.key] = undefined"
          >
            <button
              v-for="score in [1, 2, 3, 4, 5]"
              :key="score"
              type="button"
              role="radio"
              class="feedback-star-btn"
              :class="{ 'is-filled': score <= displayedScore(dim.key) }"
              :aria-checked="ratings[dim.key] === score"
              :aria-label="`${SHORT_LABELS[dim.key]} ${score} 分`"
              @mouseenter="hoverRatings[dim.key] = score"
              @focus="hoverRatings[dim.key] = score"
              @blur="hoverRatings[dim.key] = undefined"
              @click="setDimensionRating(dim.key, score)"
            >
              <AppIcon :icon="Star" />
            </button>
          </div>
          <span class="feedback-score-num">{{ displayedScore(dim.key) || '—' }}</span>
        </div>
      </div>

      <div class="feedback-tag-cloud" role="group" aria-label="体验标签">
        <button
          v-for="tag in FEEDBACK_PRESET_TAGS"
          :key="tag"
          type="button"
          class="feedback-tag-chip"
          :class="{ 'is-selected': selectedTags.includes(tag) }"
          :aria-pressed="selectedTags.includes(tag)"
          @click="toggleTag(tag)"
        >
          {{ tag }}
        </button>
      </div>

      <textarea
        v-model="comment"
        class="feedback-textarea"
        maxlength="1000"
        rows="2"
        placeholder="补充想法（选填）…"
        aria-label="补充想法"
      />

      <p v-if="!isComplete" class="feedback-incomplete-hint" role="status">
        请完成全部 5 项评分后提交（已评 {{ answeredCount }}/5）
      </p>

      <div class="feedback-form-actions">
        <button
          v-if="hasSubmitted"
          type="button"
          class="report-btn is-secondary"
          @click="isEditing = false"
        >
          <span>取消修改</span>
        </button>
        <button
          type="submit"
          class="btn btn-primary btn-block feedback-submit-btn"
          :disabled="!isComplete"
        >
          <AppIcon :icon="CheckCircle" />
          <span>{{ hasSubmitted ? '更新评价' : '提交评价' }}</span>
        </button>
      </div>

      <p v-if="exportNotice" class="feedback-notice" role="status">{{ exportNotice }}</p>
    </form>
  </section>
</template>

<style scoped>
.feedback-consent-note {
  margin: -6px 0 0;
  font-size: 12px;
  line-height: 1.5;
  color: var(--text-secondary);
}

.feedback-incomplete-hint {
  margin: 0;
  font-size: 12px;
  color: var(--text-secondary);
  text-align: center;
}

.feedback-export-controls {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.feedback-export-option {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  line-height: 1.45;
  color: var(--text-secondary);
  cursor: pointer;
}

.feedback-receipt-actions {
  flex-wrap: wrap;
}

.feedback-receipt-actions .report-btn {
  min-width: 96px;
  white-space: nowrap;
}

.report-btn.is-danger {
  color: var(--error);
}

.feedback-form-actions {
  display: flex;
  align-items: center;
  gap: 8px;
}

.feedback-submit-btn:disabled {
  opacity: 0.48;
  cursor: not-allowed;
}
</style>
