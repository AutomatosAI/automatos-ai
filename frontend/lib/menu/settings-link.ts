/**
 * PRD-293 §4.4 — the Settings link the classic rail and the classic phone menu draw at their foot,
 * beside Docs, whatever the served footer holds. Every member is shown it (each has at least the
 * You group of sections), with the served entry's description, and it is active on `/settings` and
 * on every section address under it.
 */
import { SETTINGS_HREF } from '@/lib/settings/sections'
import { isOnPrefix } from './active'

export const SETTINGS_LINK_DESCRIPTION = 'Your profile, the workspace and the install'

/** Whether `pathname` is Settings or one of its sections (`/settings/<section>`). */
export function isSettingsPath(pathname: string | null): boolean {
  return isOnPrefix(pathname, SETTINGS_HREF)
}
