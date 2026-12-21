import type { TurnEmotion } from '../domain/interview'
import type { CharacterEmotion } from './stageState'

// Prefer an explicit tone over inferring a mood from the speaker's identity.
export function replyMood(input?: TurnEmotion | null, question = false, evidence = false): CharacterEmotion {
  const label = [input?.label, input?.dominantDim].join(' ').toLowerCase()
  if (input?.level === 'negative' || /担忧|焦虑|难过|谨慎|失望|concern|worr|sad|fear|anger/.test(label)) return 'concerned'
  if (/好奇|疑问|疑惑|curious|surprise/.test(label)) return 'curious'
  if (/鼓励|共情|温和|感谢|warm|support|empathy/.test(label)) return 'warm'
  if (/严谨|专注|分析|理性|focus|analytical/.test(label)) return 'focused'
  if (input?.level === 'positive' || /兴奋|喜悦|欣喜|joy|excit/.test(label)) return 'inspired'
  if (!input?.level && input?.polarity != null) {
    if (input.polarity < -.15) return 'concerned'
    if (input.polarity > .15) return 'inspired'
  }
  return question ? 'curious' : evidence ? 'focused' : 'neutral'
}
