import cast from './cast.json'
import type { RoleSnapshot } from '../domain/interview'
import { portraitKey, studentForBackground } from './avatars'

// Only a presentation hint. Never add it to the session, catalog or export.
type SeatRole = RoleSnapshot & { campusPersonaId?: string }
// The session catalog reuses one student ID across the built-in personas.
export function rolesForStage(roles: RoleSnapshot[], background?: string): SeatRole[] {
  const campusPersonaId = studentForBackground(background)
  if (!campusPersonaId) return roles
  return roles.map(role => role.type === 'student' ? { ...role, campusPersonaId } : role)
}

export function campusAppearance(role: SeatRole) {
  return cast[portraitKey(role) as keyof typeof cast]
}

export function campusModel(role: SeatRole) {
  return campusAppearance(role).model
}
