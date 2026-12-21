<script setup lang="ts">
import { computed, onUnmounted, ref, watch } from 'vue'
import {
  ArrowLeft,
  ArrowRight,
  Check,
  Plus,
  Search,
  ShieldCheck,
  Sparkles,
  Stop,
  VolumeUp,
  X,
} from 'reicon-vue'
import type { RoleSnapshot } from '../domain/interview'
import { avatarImage } from '../services/avatars'
import { TEACHER_FILTER_TAGS, type RankedTeacher, type TeacherFilterTag } from '../services/personas'
import { getRoleTheme } from '../services/roleTheme'
import { previewRoleVoice, stopSpeech, ttsState } from '../services/tts'
import AppIcon from './AppIcon.vue'

const props = defineProps<{
  teachers: RankedTeacher[]
  selectedRoleIds: string[]
}>()

const emit = defineEmits<{
  add: [role: RoleSnapshot]
  remove: [role: RoleSnapshot]
  dragState: [active: boolean]
}>()

const thumbnails = ref<HTMLElement | null>(null)
const searchQuery = ref('')
const activeTag = ref<TeacherFilterTag>('全部')
const activeIndex = ref(0)

const touchDragRole = ref<RoleSnapshot | null>(null)
const ghostPos = ref({ x: 0, y: 0 })
const pointerStart = ref({ x: 0, y: 0, pointerId: -1 })
let pendingRole: RoleSnapshot | null = null
let suppressNextClick = false

const filteredTeachers = computed(() => {
  const q = searchQuery.value.trim().toLowerCase()
  return props.teachers.filter((item) => {
    if (activeTag.value !== '全部' && !item.tags.includes(activeTag.value)) return false
    if (!q) return true
    const haystack = [
      item.role.name,
      item.role.expertise,
      item.brief,
      item.stanceTag,
      item.selfIntro,
      item.tags.join(' '),
      item.matchReasons.join(' '),
    ]
      .join(' ')
      .toLowerCase()
    return haystack.includes(q)
  })
})

watch(filteredTeachers, (list) => {
  if (activeIndex.value >= list.length) activeIndex.value = 0
})

const activeItem = computed(() => filteredTeachers.value[activeIndex.value] ?? null)

watch(activeItem, () => {
  thumbnails.value?.querySelector('[aria-current="true"]')?.scrollIntoView({
    block: 'nearest',
    inline: 'nearest',
  })
}, { flush: 'post' })

const activeTheme = computed(() => {
  const item = activeItem.value
  if (!item) return null
  return getRoleTheme(item.role.id, item.role.name, item.role.expertise)
})

function isSelected(id: string) {
  return props.selectedRoleIds.includes(id)
}

function shortName(name: string) {
  return name.split('·')[0]?.trim() || name
}

function isPreviewSpeaking(roleId: string): boolean {
  return ttsState.speakingKey === `preview:${roleId}`
}

function handlePreviewVoice(item: RankedTeacher) {
  previewRoleVoice(item.role.id, item.role.name, item.selfIntro)
}

function handlePrev() {
  const len = filteredTeachers.value.length
  if (len <= 1) return
  activeIndex.value = (activeIndex.value - 1 + len) % len
}

function handleNext() {
  const len = filteredTeachers.value.length
  if (len <= 1) return
  activeIndex.value = (activeIndex.value + 1) % len
}

function isOverDropZone(clientX: number, clientY: number) {
  const dropzone = document.querySelector('[data-roundtable-dropzone]')
  if (!dropzone) return false
  const rect = dropzone.getBoundingClientRect()
  return clientX >= rect.left && clientX <= rect.right && clientY >= rect.top && clientY <= rect.bottom
}

function onCardPointerDown(event: PointerEvent, role: RoleSnapshot) {
  if (!event.isPrimary || event.button !== 0) return
  suppressNextClick = false
  pendingRole = role
  pointerStart.value = { x: event.clientX, y: event.clientY, pointerId: event.pointerId }
  window.addEventListener('pointermove', onWindowPointerMove, { passive: false })
  window.addEventListener('pointerup', onWindowPointerUp)
  window.addEventListener('pointercancel', onWindowPointerCancel)
}

function onWindowPointerMove(event: PointerEvent) {
  if (!pendingRole || event.pointerId !== pointerStart.value.pointerId) return
  const dx = event.clientX - pointerStart.value.x
  const dy = event.clientY - pointerStart.value.y

  if (!touchDragRole.value) {
    const sideways = Math.abs(dx) > 16 && Math.abs(dx) > Math.abs(dy) * 1.2
    const splitLayout = window.matchMedia('(min-width: 960px), (min-width: 590px) and (max-height: 560px)').matches
    if (sideways && (!splitLayout || dx > 0)) {
      cleanupTouchDrag()
      if (dx < 0) handleNext()
      else handlePrev()
      suppressNextClick = true
      return
    }
    if (splitLayout ? dx < -16 : dy < -16) {
      suppressNextClick = true
      if (isSelected(pendingRole.id)) return
      touchDragRole.value = pendingRole
      ghostPos.value = { x: event.clientX, y: event.clientY }
      emit('dragState', true)
      event.preventDefault()
    }
    return
  }

  event.preventDefault()
  ghostPos.value = { x: event.clientX, y: event.clientY }
  emit('dragState', true)
}

function onWindowPointerUp(event: PointerEvent) {
  if (event.pointerId !== pointerStart.value.pointerId) return
  if (touchDragRole.value && isOverDropZone(event.clientX, event.clientY)) {
    emit('add', touchDragRole.value)
  }
  cleanupTouchDrag()
}

function onWindowPointerCancel(event: PointerEvent) {
  if (event.pointerId !== pointerStart.value.pointerId) return
  cleanupTouchDrag()
}

function cleanupTouchDrag() {
  pendingRole = null
  touchDragRole.value = null
  emit('dragState', false)
  window.removeEventListener('pointermove', onWindowPointerMove)
  window.removeEventListener('pointerup', onWindowPointerUp)
  window.removeEventListener('pointercancel', onWindowPointerCancel)
}

function onDeckCardClick(event: MouseEvent, role: RoleSnapshot) {
  // Swipes can end with a synthesized click. Keyboard activation has detail 0.
  if (suppressNextClick && event.detail !== 0) return
  toggleTeacher(role)
}

function toggleTeacher(role: RoleSnapshot) {
  if (isSelected(role.id)) emit('remove', role)
  else emit('add', role)
}

onUnmounted(() => {
  cleanupTouchDrag()
  if (ttsState.speakingKey?.startsWith('preview:')) {
    stopSpeech()
  }
})
</script>

<template>
  <section class="teacher-circular-overlay liquid-glass-sheet sp-teacher-strip" aria-label="智能推荐导师列表">
    <div class="teacher-filter-row">
      <div class="teacher-search-box liquid-glass-pill">
        <AppIcon :icon="Search" />
        <input
          v-model="searchQuery"
          type="search"
          class="teacher-search-input"
          placeholder="搜索导师"
          aria-label="搜索导师姓名、专长或立场"
        />
        <button
          v-if="searchQuery"
          type="button"
          class="teacher-search-clear"
          aria-label="清空搜索"
          @click="searchQuery = ''"
        >
          <AppIcon :icon="X" />
        </button>
      </div>

      <div class="teacher-tag-scroll" role="group" aria-label="导师方向筛选">
        <button
          v-for="tag in TEACHER_FILTER_TAGS"
          :key="tag"
          type="button"
          class="filter-tag-pill"
          :class="{ 'is-active': activeTag === tag }"
          :aria-pressed="activeTag === tag"
          @click="activeTag = tag"
        >
          {{ tag }}
        </button>
      </div>
    </div>

    <div
      v-if="activeItem && activeTheme"
      class="ct-stage-grid sp-teacher-grid"
      :style="{ '--role-accent': activeItem.accent }"
    >
      <div class="sp-teacher-deck">
        <button
          type="button"
          class="ct-card-photo sp-teacher-photo is-active"
          :class="{ 'is-seated': isSelected(activeItem.role.id) }"
          :aria-pressed="isSelected(activeItem.role.id)"
          :aria-label="`${shortName(activeItem.role.name)} · ${activeItem.role.expertise} · 推荐分 ${activeItem.matchPercent} · 入席`"
          aria-keyshortcuts="ArrowLeft ArrowRight"
          @keydown.left.prevent="handlePrev"
          @keydown.right.prevent="handleNext"
          @pointerdown="onCardPointerDown($event, activeItem.role)"
          @click="onDeckCardClick($event, activeItem.role)"
        >
          <img
            v-if="avatarImage(activeItem.role)"
            :src="avatarImage(activeItem.role)"
            alt=""
            draggable="false"
            class="ct-photo-img"
          />
          <span v-else class="ct-photo-fallback">{{ shortName(activeItem.role.name).slice(0, 1) }}</span>
        </button>
        <div
          v-if="filteredTeachers.length > 1"
          ref="thumbnails"
          class="teacher-thumbnails"
          role="group"
          aria-label="切换导师"
        >
          <button
            v-for="(item, index) in filteredTeachers"
            :key="item.role.id"
            type="button"
            :aria-current="index === activeIndex"
            :aria-label="`查看${item.role.name}`"
            :title="item.role.name"
            @click="activeIndex = index"
          >
            <img v-if="avatarImage(item.role)" :src="avatarImage(item.role)" alt="" draggable="false" />
            <span v-else>{{ shortName(item.role.name).slice(0, 1) }}</span>
          </button>
        </div>
      </div>

      <div :key="activeItem.role.id" class="sp-teacher-info">
        <div class="sp-teacher-copy">
          <div class="sp-teacher-badges-row">
            <span class="sp-teacher-name" aria-live="polite">{{ shortName(activeItem.role.name) }}</span>
            <span class="sp-match-pill" :class="{ 'is-top': activeItem.recommended }">
              <AppIcon v-if="activeItem.recommended" :icon="Sparkles" />
              <span>推荐 {{ activeItem.matchPercent }}</span>
            </span>
            <span class="sp-stance-pill">{{ activeItem.stanceTag }}</span>
          </div>

          <div class="sp-teacher-title-row">
            <h3 class="sp-teacher-expertise">{{ activeItem.role.expertise }}</h3>
            <button
              v-if="ttsState.supported"
              type="button"
              class="sp-voice-preview-btn"
              :class="{ 'is-speaking': isPreviewSpeaking(activeItem.role.id) }"
              :aria-label="isPreviewSpeaking(activeItem.role.id) ? '停止试听声线' : `听${shortName(activeItem.role.name)}声线与自述`"
              @click="handlePreviewVoice(activeItem)"
            >
              <AppIcon :icon="isPreviewSpeaking(activeItem.role.id) ? Stop : VolumeUp" />
              <span>{{ isPreviewSpeaking(activeItem.role.id) ? '播报中' : `听 TA 声线 · ${activeTheme.voiceProfile.toneLabel}` }}</span>
              <span v-if="isPreviewSpeaking(activeItem.role.id)" class="sp-voice-wave" aria-hidden="true">
                <i /><i /><i />
              </span>
            </button>
          </div>

          <p class="teacher-summary">{{ activeItem.brief }}</p>
        </div>
      </div>

      <details :key="'details-' + activeItem.role.id" class="teacher-details">
        <summary>导师自述与推荐理由</summary>
        <div class="sp-teacher-copy">
          <p
            class="sp-teacher-self-intro"
            :style="{ borderLeftColor: activeItem.accent }"
          >
            「{{ activeItem.selfIntro }}」
          </p>

          <ul v-if="activeItem.matchReasons.length" class="sp-teacher-reasons">
            <li v-for="(reason, rIdx) in activeItem.matchReasons.slice(0, 2)" :key="rIdx">
              <span class="sp-reason-dot" :style="{ background: activeItem.accent }" aria-hidden="true" />
              <span>{{ reason }}</span>
            </li>
          </ul>

          <p class="sp-teacher-boundary">
            <AppIcon :icon="ShieldCheck" />
            <span>边界提示：{{ activeTheme.avoid || activeItem.role.knowledgeBoundary }}</span>
          </p>
        </div>
      </details>

      <div class="ct-controls-row sp-teacher-controls">
        <div class="sp-controls-left">
          <div class="ct-arrow-group">
            <button
              type="button"
              class="ct-arrow-btn"
              aria-label="上一位导师"
              :disabled="filteredTeachers.length === 1"
              @click="handlePrev"
            >
              <AppIcon :icon="ArrowLeft" />
            </button>
            <button
              type="button"
              class="ct-arrow-btn"
              aria-label="下一位导师"
              :disabled="filteredTeachers.length === 1"
              @click="handleNext"
            >
              <AppIcon :icon="ArrowRight" />
            </button>
          </div>
          <span class="sp-deck-counter">{{ activeIndex + 1 }} / {{ filteredTeachers.length }}</span>
          <span v-if="!isSelected(activeItem.role.id)" class="sp-drag-hint">拖动头像入席</span>
        </div>

        <button
          type="button"
          class="ct-seat-btn sp-seat-action-btn"
          :class="{ 'is-seated': isSelected(activeItem.role.id) }"
          :aria-label="isSelected(activeItem.role.id) ? `移除${activeItem.role.name}` : `邀请${activeItem.role.name}入席`"
          @click="toggleTeacher(activeItem.role)"
        >
          <AppIcon :icon="isSelected(activeItem.role.id) ? Check : Plus" />
          <span>{{ isSelected(activeItem.role.id) ? '已入席' : '邀请入席' }}</span>
        </button>
      </div>
    </div>

    <p v-else class="teacher-empty-tip">暂无符合筛选条件的导师</p>

    <Teleport to="body">
      <div
        v-if="touchDragRole"
        class="role-drag-ghost"
        :style="{ left: `${ghostPos.x}px`, top: `${ghostPos.y}px` }"
        aria-hidden="true"
      >
        <img
          v-if="avatarImage(touchDragRole)"
          :src="avatarImage(touchDragRole)"
          :alt="touchDragRole.name"
          class="avatar-img avatar-xs"
        />
        <span>拖入圆桌 · {{ shortName(touchDragRole.name) }}</span>
      </div>
    </Teleport>
  </section>
</template>

<style scoped>
.teacher-circular-overlay.sp-teacher-strip {
  position: relative;
  inset: auto;
  width: auto;
  margin: 0;
  max-height: none;
  text-shadow: none;
  --portrait-size: clamp(128px, min(11vw, 19dvh), 160px);
  background: var(--glass-bg-strong);
  padding: 14px 16px;
  gap: 12px;
}

.sp-teacher-strip .teacher-filter-row {
  min-width: 0;
  flex-direction: row;
  align-items: center;
}

.teacher-filter-row .teacher-search-box {
  flex: 1 0 clamp(118px, 32%, 224px);
  min-width: 0;
  height: 34px;
  border: 1px solid var(--line);
  box-shadow: none;
}

.teacher-filter-row .teacher-tag-scroll {
  gap: 4px;
}

.teacher-filter-row .filter-tag-pill {
  min-width: 0;
  padding: 5px 12px;
}

.teacher-filter-row .filter-tag-pill:focus-visible,
.teacher-thumbnails button:focus-visible {
  outline-offset: -2px;
}

.sp-teacher-strip .sp-teacher-grid {
  align-items: start;
  grid-template-columns: var(--portrait-size) minmax(0, 1fr);
  gap: 10px 16px;
  padding: 0;
}

.sp-teacher-grid .sp-teacher-deck {
  height: auto;
  min-width: 0;
}

.sp-teacher-deck .sp-teacher-photo {
  display: block;
  position: relative;
  width: 100%;
  height: auto;
  aspect-ratio: 1;
  border: 1px solid var(--line);
  border-radius: 16px;
  background: var(--surface);
  box-shadow: none;
  cursor: grab;
  touch-action: none;
  user-select: none;
  will-change: auto;
}

.sp-teacher-deck .sp-teacher-photo.is-seated {
  border-color: var(--role-accent);
  cursor: pointer;
}

.sp-teacher-photo:not(.is-seated):active {
  cursor: grabbing;
}

.sp-teacher-photo .ct-photo-img,
.teacher-thumbnails img {
  display: block;
  width: 100%;
  height: 100%;
  object-fit: contain;
  pointer-events: none;
}

.teacher-thumbnails {
  display: flex;
  gap: 4px;
  margin-top: 6px;
  overflow-x: auto;
  scrollbar-width: none;
}

.teacher-thumbnails button {
  flex: 0 0 calc((100% - 12px) / 4);
  aspect-ratio: 1;
  padding: 1px;
  border: 2px solid transparent;
  border-radius: 10px;
  background: transparent;
  cursor: pointer;
}

.teacher-thumbnails img {
  border-radius: 7px;
}

.teacher-thumbnails button:hover {
  border-color: var(--line-strong);
}

.teacher-thumbnails button[aria-current='true'] {
  border-color: var(--role-accent);
}

.sp-teacher-grid .sp-teacher-info {
  display: block;
  min-width: 0;
  overflow-wrap: anywhere;
}

.sp-teacher-info .sp-teacher-name {
  font-size: 18px;
  line-height: 1.35;
}

.sp-teacher-info .sp-match-pill,
.sp-teacher-info .sp-stance-pill,
.sp-teacher-controls .sp-seat-action-btn.is-seated {
  color: color-mix(in srgb, var(--role-accent) 48%, var(--text));
  background: color-mix(in srgb, var(--role-accent) 12%, var(--bg-elevated));
  border-color: color-mix(in srgb, var(--role-accent) 25%, transparent);
}

.teacher-summary {
  margin: 4px 0 0;
  color: var(--text-secondary);
  line-height: 1.6;
  font-size: 13px;
}

.teacher-details {
  grid-column: 1 / -1;
  grid-row: 3;
  border-top: 1px solid var(--line);
}

.teacher-details summary {
  padding-top: 10px;
  color: var(--text-secondary);
  font-size: 12px;
  cursor: pointer;
}

.teacher-details[open] summary {
  padding-bottom: 10px;
}

.teacher-details .sp-teacher-self-intro,
.teacher-details .sp-teacher-boundary {
  display: flex;
  overflow: visible;
  color: var(--text-secondary);
}

.sp-teacher-grid .sp-teacher-controls {
  grid-column: 1 / -1;
  margin: 0;
}

.sp-teacher-controls .ct-arrow-btn:disabled {
  opacity: 0.45;
  cursor: default;
}

.sp-teacher-controls .sp-seat-action-btn:not(.is-seated) {
  background: var(--chip-active-bg);
  color: var(--chip-active-text);
}

@media (max-width: 959px) {
  .teacher-circular-overlay.sp-teacher-strip {
    --portrait-size: clamp(92px, min(30vw, 17dvh), 144px);
    padding: 10px;
    gap: 8px;
    border-radius: 20px;
  }

  .sp-teacher-strip .sp-teacher-grid {
    gap: 8px 10px;
  }

  .teacher-thumbnails,
  .teacher-summary {
    display: none;
  }

  .sp-teacher-info .sp-teacher-name {
    font-size: 15px;
  }

  .sp-teacher-info .sp-voice-preview-btn {
    white-space: normal;
    min-height: 28px;
    height: auto;
  }

}
</style>
