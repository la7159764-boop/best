<script setup lang="ts">
import { computed, defineAsyncComponent, onMounted, onUnmounted, ref, watch } from 'vue'
import { onboardingState } from '../services/onboarding'
import { useRoute } from 'vue-router'
import { avatarImage } from '../services/avatars'
import type { RoleSnapshot } from '../domain/interview'
import {
  stageState,
  triggerStageAddRole,
  triggerStageBubbleClick,
  triggerStageBubbleEvidenceClick,
  triggerStageSaveRole,
  triggerStageSelectRole,
} from '../services/stageState'
import ParticipantEditDialog from './ParticipantEditDialog.vue'
import MobileCaption from './MobileCaption.vue'

const RoundtableScene = defineAsyncComponent(() => import('./RoundtableScene.vue'))
const route = useRoute()
const container = ref<HTMLElement>()
const portraitLayout = window.matchMedia('(max-width: 959px)')
const compact = ref(portraitLayout.matches)
const smallMeeting = computed(() => compact.value && route.name === 'interview')
const layoutObserver = new ResizeObserver(measureDock)
function measureDock() {
  const dock = document.querySelector<HTMLElement>('.iv-mobile-dock')
  if (container.value && smallMeeting.value && dock) {
    container.value.style.setProperty('--dock-top', dock.offsetTop + 'px')
  }
}
function watchDock() {
  layoutObserver.disconnect()
  if (!smallMeeting.value) return
  const dock = document.querySelector('.iv-mobile-dock')
  if (dock) layoutObserver.observe(dock)
  measureDock()
}
function updateLayout() {
  compact.value = portraitLayout.matches
  measureDock()
}
onMounted(() => {
  watchDock()
  window.addEventListener('resize', updateLayout)
})
watch([smallMeeting, () => stageState.sceneKey, () => stageState.condensedProgress,
  () => stageState.inspectedRoleId, () => Boolean(stageState.speechBubble)], watchDock, { flush: 'post' })
onUnmounted(() => {
  layoutObserver.disconnect()
  window.removeEventListener('resize', updateLayout)
})

const dragActive = ref(false)
const participantDialog = ref<InstanceType<typeof ParticipantEditDialog>>()

const sceneActivated = ref(!stageState.introLogoActive || !onboardingState.introActive)

watch(
  () => [stageState.introLogoActive, onboardingState.introActive],
  ([logoActive, introActive]) => {
    if (!logoActive || !introActive) sceneActivated.value = true
  },
  { immediate: true },
)

const stageMotionStyle = computed(() => {
  const p = stageState.condensedProgress
  const eased = p * p * (3 - 2 * p)
  return {
    '--scene-lift': `${-44 * eased}px`,
    '--scene-scale': `${1 - eased * 0.12}`,
    '--scene-opacity': `${1 - eased * 0.85}`,
    '--scene-label-opacity': `${Math.max(0, 1 - p * 1.6)}`,
  }
})

function onDragOver(event: DragEvent) {
  if (!stageState.editable) return
  event.preventDefault()
  dragActive.value = true
  if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy'
}

function onDragLeave() {
  dragActive.value = false
}

function onDrop(event: DragEvent) {
  dragActive.value = false
  if (!stageState.editable) return
  event.preventDefault()
  const roleId = event.dataTransfer?.getData('application/x-roundtable-role')
  const role = stageState.catalogRoles.find((item) => item.id === roleId)
  if (role) triggerStageAddRole(role)
}

function handleSelectRole(role: RoleSnapshot) {
  if (triggerStageSelectRole(role)) return
  participantDialog.value?.open(role)
}
</script>

<template>
  <section
    ref="container"
    v-show="stageState.visible"
    class="persistent-roundtable"
    :class="{
      'is-small-meeting': smallMeeting,
      'is-condensed': stageState.condensedProgress > 0.85,
      'is-student-focus': stageState.cameraMode === 'student-third-person',
    }"
    :style="stageMotionStyle"
    aria-label="圆桌主舞台"
  >
    <MobileCaption v-if="smallMeeting && stageState.speechBubble && stageState.condensedProgress < .62"
      :bubble="stageState.speechBubble" />
    <div
      class="roundtable-panel"
      :class="{ 'is-role-dragover': dragActive }"
      data-roundtable-dropzone
      @dragover="onDragOver"
      @dragleave="onDragLeave"
      @drop="onDrop"
    >
      <Transition name="studio-reveal">
        <div v-if="!stageState.ready" class="studio-loading" role="status">
          <div class="studio-loading-faces" aria-hidden="true">
            <img v-for="person in stageState.roles" :key="person.id" :src="avatarImage(person)" alt="" />
          </div>
          <span>正在布置圆桌…</span>
        </div>
      </Transition>
      <RoundtableScene
        v-if="sceneActivated"
        :roles="stageState.roles"
        :turn-id="stageState.turnId"
        :scene-key="stageState.sceneKey"
        :camera-mode="stageState.cameraMode"
        :active-role-id="stageState.inspectedRoleId ?? stageState.activeRoleId"
        :thinking-role-id="stageState.thinkingRoleId"
        :link-from-role-id="stageState.linkFromRoleId"
        :link-to-role-id="stageState.linkToRoleId"
        :role-actions="stageState.roleActions"
        :role-emotions="stageState.roleEmotions"
        :fly-in-token="stageState.flyInToken"
        :speech-bubble="smallMeeting ? null : stageState.speechBubble"
        :labels-visible="stageState.condensedProgress < 0.62"
        @select="handleSelectRole"
        @bubble-click="triggerStageBubbleClick"
        @bubble-evidence-click="triggerStageBubbleEvidenceClick"
      />
    </div>

    <ParticipantEditDialog ref="participantDialog" @save="triggerStageSaveRole" />
  </section>
</template>

<style scoped>
.studio-loading {
  position: absolute;
  inset: 0;
  z-index: 2;
  display: grid;
  justify-items: center;
  align-content: center;
  gap: 14px;
  pointer-events: none;
  color: var(--text-secondary);
  font-size: 13px;
  background: var(--stage-backdrop);
}
.studio-loading-faces { display: flex; justify-content: center; }
.studio-loading-faces img {
  width: clamp(48px, 6vw, 88px);
  height: auto;
  aspect-ratio: 1;
  border: 3px solid var(--bg-elevated);
  border-radius: 50%;
  box-shadow: var(--glass-shadow);
}
.studio-loading-faces img + img { margin-left: -12px; }
@media (prefers-reduced-motion: no-preference) {
  .studio-reveal-leave-active { transition: opacity 260ms ease; }
  .studio-reveal-leave-to { opacity: 0; }
}
/* Keep the entire room between the fixed conversation tools and composer. */
.persistent-roundtable.is-small-meeting {
  display: flex;
  flex-direction: column;
  gap: 6px;
  top: calc(118px + var(--safe-top));
  bottom: auto;
  width: calc(100% - 24px);
  max-width: 536px;
  height: max(150px, calc(var(--dock-top, 100dvh - 240px) - 126px - var(--safe-top)));
  overflow: hidden;
  background: transparent;
}
.is-small-meeting .roundtable-panel {
  flex: 1;
  height: auto;
  min-height: 0;
  border-radius: 22px;
  box-shadow: var(--glass-shadow);
  overflow: hidden;
}
@media (max-width: 959px) and (orientation: landscape) and (max-height: 560px) {
  .persistent-roundtable.is-small-meeting {
    left: 10px;
    right: auto;
    top: calc(65px + var(--safe-top));
    width: calc(51% - 16px);
    height: calc(100dvh - 146px - var(--safe-top) - var(--safe-bottom));
  }
  :global(.mobile-app-shell[data-route='interview'] .stage-top-slot) {
    position: fixed;
    top: calc(58px + var(--safe-top));
    width: 49%;
    right: 0;
  }
  :global(.mobile-app-shell[data-route='interview'] .iv-mobile-dock.meeting-bottom-dock) {
    width: calc(49% - 20px);
    left: auto;
    right: 10px;
    transform: none;
    max-height: calc(100dvh - 202px - var(--safe-bottom) - var(--safe-top));
    overflow-y: auto;
  }
}
</style>
