<script setup lang="ts">
import { computed, onUnmounted, ref, useId, watch } from 'vue'
import { reducedMotion } from '../services/motion'
import { AngleUp, ArrowRight, Sparkles, Stop, VolumeUp } from 'reicon-vue'
import { studentPersonaAvatar } from '../services/avatars'
import type { StudentPersona } from '../services/personas'
import { stopSpeech, toggleSpeak, ttsState } from '../services/tts'
import AppIcon from './AppIcon.vue'

const props = defineProps<{
  personas: StudentPersona[]
  activeId: string
  similarityMap?: Record<string, number>
  matchReasonsMap?: Record<string, string[]>
}>()

const emit = defineEmits<{
  select: [persona: StudentPersona]
  confirm: [persona: StudentPersona]
}>()

// Keep a pair together when one of the profiles opens across both columns.
const rows = computed(() => {
  const result: { items: StudentPersona[]; hasActive: boolean }[] = []
  for (let i = 0; i < props.personas.length; i += 2) {
    const items = props.personas.slice(i, i + 2)
    result.push({ items, hasActive: items.some((persona) => persona.id === props.activeId) })
  }
  return result
})

const list = ref<HTMLElement>()
watch(() => props.activeId, (id, previous) => {
  if (!list.value) return
  const header = document.getElementById(`${listId}-${id || previous}`)
  if (header && list.value.contains(header)) {
    if (!id) header.focus({ preventScroll: true })
    header.scrollIntoView({
      block: 'nearest',
      behavior: reducedMotion.matches ? 'instant' : 'smooth',
    })
  }
}, { flush: 'post' })

const listId = useId()

function gradeChar(grade: number) {
  return ['一', '二', '三', '四', '五'][Math.max(0, Math.min(4, grade - 1))] ?? String(grade)
}

function reasonsFor(persona: StudentPersona): string[] {
  const custom = props.matchReasonsMap?.[persona.id]
  if (custom?.length) return custom.slice(0, 3)
  return [
    `阶段特征：${persona.shortTag} · 每周 ${persona.weeklyHours} 小时`,
    `核心诉求：${persona.coreNeeds.slice(0, 2).join('、')}`,
  ]
}

function speakKeyFor(persona: StudentPersona): string {
  return `stu-intro:${persona.id}`
}

function isSpeakingPersona(persona: StudentPersona): boolean {
  return ttsState.speakingKey === speakKeyFor(persona)
}

function handleSpeakIntro(persona: StudentPersona) {
  toggleSpeak(speakKeyFor(persona), persona.selfIntro, 'stu-default', persona.name)
}

onUnmounted(() => {
  if (ttsState.speakingKey?.startsWith('stu-intro:')) {
    stopSpeech()
  }
})
</script>

<template>
  <div ref="list" class="cc-rows-2col sp-student-accordion" role="group" aria-label="学生画像推荐列表">
    <div
      v-for="(row, rowIdx) in rows"
      :key="rowIdx"
      class="cc-row sp-student-row"
      :class="{ 'has-active': row.hasActive }"
    >
      <div
        v-for="persona in row.items"
        :key="persona.id"
        class="cc-row-card sp-student-card"
        :class="{
          active: activeId === persona.id,
          collapsed: row.hasActive && activeId !== persona.id,
        }"
      >
        <button
          type="button"
          :id="`${listId}-${persona.id}`"
          class="student-summary"
          :aria-expanded="activeId === persona.id"
          @click="emit('select', persona)"
        >
          <img
            :src="studentPersonaAvatar(persona.id)"
            alt=""
            class="student-portrait"
            draggable="false"
          />
          <span class="student-caption">
            <span class="sp-hero-name-line">
              <strong class="sp-hero-name">{{ persona.name }}</strong>
              <span v-if="similarityMap?.[persona.id] !== undefined" class="sp-hero-sim">
                推荐 {{ similarityMap[persona.id] }}
              </span>
            </span>
            <span class="sp-hero-sub">
              {{ activeId === persona.id ? `${persona.major} · 大${gradeChar(persona.grade)}` : persona.shortTag }}
              · <span>{{ persona.weeklyHours }} 小时/周</span>
            </span>
            <span class="student-brief">{{ persona.brief }}</span>
          </span>
          <AppIcon v-if="row.hasActive" :icon="activeId === persona.id ? AngleUp : ArrowRight" />
        </button>

        <div v-if="activeId === persona.id" class="sp-expanded-shell">
          <div class="sp-expanded-body">
            <blockquote class="sp-self-intro-bubble">
              <div class="student-intro-head">
                <span class="sp-intro-kicker">画像自述</span>
                <button
                  v-if="ttsState.supported"
                  type="button"
                  class="sp-tts-btn"
                  :class="{ 'is-speaking': isSpeakingPersona(persona) }"
                  :aria-label="isSpeakingPersona(persona) ? `停止播放${persona.name}的自述` : `试听${persona.name}的画像自述`"
                  @click="handleSpeakIntro(persona)"
                >
                  <AppIcon :icon="isSpeakingPersona(persona) ? Stop : VolumeUp" />
                  <span>{{ isSpeakingPersona(persona) ? '停止' : '试听自述' }}</span>
                  <span v-if="isSpeakingPersona(persona)" class="sp-voice-wave" aria-hidden="true">
                    <i /><i /><i />
                  </span>
                </button>
              </div>
              <p class="sp-intro-text">「{{ persona.selfIntro }}」</p>
            </blockquote>

            <!-- Why it matches you (local + LEPIS fused reasons) -->
            <div class="sp-match-reason-box">
              <div class="sp-match-reason-head">
                <AppIcon :icon="Sparkles" />
                <span>为什么像你</span>
              </div>
              <ul class="sp-match-reason-list">
                <li v-for="(reason, rIdx) in reasonsFor(persona)" :key="rIdx">
                  {{ reason }}
                </li>
              </ul>
            </div>

            <!-- Core Needs & Courses Badges -->
            <div class="sp-meta-chip-groups">
              <div class="sp-chip-line">
                <span class="sp-chip-label">核心诉求</span>
                <div class="sp-chip-wrap">
                  <span v-for="need in persona.coreNeeds" :key="need" class="sp-need-chip">
                    {{ need }}
                  </span>
                </div>
              </div>
              <div class="sp-chip-line">
                <span class="sp-chip-label">已修与约束</span>
                <div class="sp-chip-wrap">
                  <span v-for="course in persona.courses" :key="course" class="sp-course-chip">
                    {{ course }}
                  </span>
                  <span class="sp-hours-chip">每周 {{ persona.weeklyHours }}h</span>
                </div>
              </div>
            </div>

            <p v-if="persona.riskFocus" class="sp-risk-note">
              主要顾虑：{{ persona.riskFocus }}
            </p>

            <div class="sp-expanded-actions">
              <button
                type="button"
                class="sp-collapse-btn"
                @click="emit('select', persona)"
              >
                收起
              </button>
              <button
                type="button"
                class="sp-confirm-btn"
                @click="emit('confirm', persona)"
              >
                <span>用此画像去选导师</span>
                <AppIcon :icon="ArrowRight" />
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.sp-student-accordion {
  container-type: inline-size;
}

.sp-student-accordion .sp-student-row {
  height: auto;
  min-height: 0;
  gap: 10px;
}

.sp-student-row .sp-student-card {
  min-width: 0;
  border-color: var(--line);
  background: var(--bg-elevated);
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
  will-change: auto;
}

.sp-student-row .sp-student-card::after {
  content: none;
}

.sp-student-row .sp-student-card:is(.active, :hover) {
  border-color: var(--accent-border);
}

.student-summary {
  display: flex;
  flex-direction: column;
  align-items: stretch;
  width: 100%;
  height: 100%;
  padding: 0;
  border: none;
  border-radius: inherit;
  text-align: left;
  background: transparent;
  color: var(--text);
  cursor: pointer;
  scroll-margin: 12px;
}

.student-summary:focus-visible {
  outline-offset: -2px;
}

.student-portrait {
  display: block;
  width: 100%;
  aspect-ratio: 1;
  object-fit: contain;
  background: var(--surface);
  flex-shrink: 0;
}

.student-caption {
  display: grid;
  min-width: 0;
  align-content: center;
  gap: 4px;
  padding: 10px 12px 12px;
  line-height: 1.45;
}

.student-caption .sp-hero-name-line {
  justify-content: space-between;
  gap: 4px;
}

.student-caption .sp-hero-sim {
  white-space: nowrap;
  background: var(--accent-soft);
  color: color-mix(in srgb, var(--accent) 78%, var(--text));
}

.student-caption .sp-hero-sub > span {
  white-space: nowrap;
}

.student-brief {
  font-size: 12px;
}

.has-active .student-summary {
  flex-direction: row;
  align-items: center;
  gap: 12px;
  height: auto;
  padding: 12px 14px 0;
}

.has-active .student-portrait {
  width: clamp(80px, 30cqi, 138px);
  border-radius: 12px;
}

.has-active .student-caption {
  flex: 1;
  padding: 0;
}

.has-active .sp-hero-name-line {
  justify-content: flex-start;
  column-gap: 8px;
}

.active .sp-hero-name {
  font-size: 18px;
}

.active .student-brief {
  font-size: 13px;
}

.collapsed .student-summary {
  padding: 10px 12px;
}

.collapsed .student-portrait {
  width: 56px;
}

.student-intro-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

@container (max-width: 350px) {
  .student-caption {
    padding: 8px;
  }

  .student-caption .sp-hero-sim {
    padding-inline: 5px;
  }

  .has-active .student-summary {
    padding-inline: 10px;
    gap: 8px;
  }

  .student-caption .sp-hero-name {
    font-size: 14px;
  }
}
</style>
