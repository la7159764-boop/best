<script setup lang="ts">
import { computed } from 'vue'
import { FileText, Stop, VolumeHigh } from 'reicon-vue'
import {
  type StageSpeechBubble, triggerStageBubbleClick, triggerStageBubbleEvidenceClick,
} from '../services/stageState'
import { toggleSpeak, ttsState } from '../services/tts'
import AppIcon from './AppIcon.vue'

const props = defineProps<{ bubble: StageSpeechBubble }>()
const reading = computed(() => ttsState.speakingKey === 'turn:' + props.bubble.turnId)
</script>

<template>
  <div class="turn-caption" :key="bubble.turnId">
    <div class="caption-top">
      <strong>{{ bubble.roleName.split('·')[0].trim() }}</strong>
      <span>第 {{ bubble.round ?? bubble.seq }} 轮 · 点开全文</span>
      <button v-if="bubble.evidenceCount" type="button" class="caption-evidence"
        @click="triggerStageBubbleEvidenceClick(bubble, $event)">
        <AppIcon :icon="FileText" />{{ bubble.evidenceCount }} 份依据
      </button>
      <button v-if="ttsState.supported" type="button" :aria-label="reading ? '停止朗读' : '朗读发言'"
        @click="toggleSpeak('turn:' + bubble.turnId, bubble.text, bubble.roleId, bubble.roleName, bubble.emotion)">
        <AppIcon :icon="reading ? Stop : VolumeHigh" />
      </button>
    </div>
    <button class="caption-text" type="button" aria-label="查看完整发言"
      @click="triggerStageBubbleClick(bubble)">{{ bubble.headline || bubble.text }}</button>
  </div>
</template>

<style scoped>
.turn-caption {
  position: relative;
  flex: none;
  padding: 7px 13px 10px;
  border: 1px solid var(--glass-border);
  border-radius: 18px;
  background: var(--modal-bg);
  color: var(--text);
  box-shadow: 0 5px 18px #18203926;
}
.caption-top {
  display: flex;
  gap: 8px;
  align-items: center;
  color: var(--text-secondary);
  font-size: 12px;
}
.caption-top strong { color: var(--text); font-size: 14px; }
.caption-top span { margin-right: auto; }
.turn-caption button {
  color: inherit;
  background: none;
  border: none;
  padding: 0;
  font-size: inherit;
}
.caption-top button {
  min-width: 30px;
  min-height: 30px;
  display: inline-flex;
  gap: 4px;
  align-items: center;
  justify-content: center;
}
.caption-top .caption-evidence { color: var(--accent); }
.turn-caption .caption-text {
  display: -webkit-box;
  width: 100%;
  overflow: hidden;
  font-size: 14px;
  line-height: 1.5;
  height: 3em;
  text-align: left;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
}
@media (max-height: 740px) {
  .turn-caption .caption-text { font-size: 13px; line-height: 1.35; height: 2.7em; }
}
@media (max-height: 599px) {
  .turn-caption .caption-text { height: 1.5em; -webkit-line-clamp: 1; }
}
</style>
