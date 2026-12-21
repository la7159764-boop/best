import type { RoleSnapshot } from '../domain/interview'

const key = 'zhiwu:live-role-overrides:v1'
export type RoleDisplayOverrides = Record<string, Partial<Pick<RoleSnapshot, 'name' | 'expertise' | 'knowledgeBoundary'>>>

// Keep display overrides local. The server's catalog and submitted role IDs stay untouched.
export function liveDisplayOverrides(): Record<string, RoleDisplayOverrides> {
  try {
    const saved = JSON.parse(localStorage.getItem(key) ?? '{}')
    if (saved && typeof saved === 'object' && !Array.isArray(saved)) return saved
  } catch {
    // Storage may be unavailable or contain an incomplete record.
  }
  return {}
}

export function persistLiveRoleOverrides(sessionId: string, overrides: RoleDisplayOverrides) {
  try {
    localStorage.setItem(key, JSON.stringify({ ...liveDisplayOverrides(), [sessionId]: overrides }))
  } catch {
    // The interview can still proceed without local display preferences.
  }
}

export function removeLiveRoleOverrides(sessionId: string) {
  try {
    const all = liveDisplayOverrides()
    if (!(sessionId in all)) return
    delete all[sessionId]
    localStorage.setItem(key, JSON.stringify(all))
  } catch {
    // Ignore storage errors when cleaning up local display preferences.
  }
}

export function displayRoles(roles: RoleSnapshot[], overrides?: RoleDisplayOverrides): RoleSnapshot[] {
  if (!overrides) return roles
  return roles.map((role) => {
    const patch = overrides[role.id]
    if (!patch) return role
    return {
      ...role,
      name: patch.name?.trim() || role.name,
      expertise: patch.expertise?.trim() || role.expertise,
      knowledgeBoundary: patch.knowledgeBoundary?.trim() || role.knowledgeBoundary,
    }
  })
}
