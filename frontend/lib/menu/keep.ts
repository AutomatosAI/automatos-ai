/**
 * PRD-288 §9.4 — the last menu a workspace was served, kept on this device so the next visit
 * draws it at once and then refreshes it.
 *
 * One copy per workspace id, in localStorage. What is read back is external data: it goes
 * through the same check as the server's answer (lib/menu/parse.ts), and anything unreadable or
 * the wrong shape is ignored, as if nothing were kept. Storage that is blocked (a private window)
 * keeps nothing, and the menu comes from the server on each visit.
 */
import { ACTIVE_WORKSPACE_STORAGE_KEY } from '@/lib/device-token'

import { parseMenuDocument } from './parse'
import type { MenuDocument } from './types'

export const KEPT_MENU_KEY_PREFIX = 'automatos.menu.'

export function keptMenuKey(workspaceId: string): string {
  return `${KEPT_MENU_KEY_PREFIX}${workspaceId}`
}

/** The menu kept for this workspace, or null when none is kept or it cannot be read. */
export function readKeptMenu(workspaceId: string): MenuDocument | null {
  try {
    const raw = window.localStorage.getItem(keptMenuKey(workspaceId))
    return raw === null ? null : parseMenuDocument(JSON.parse(raw))
  } catch {
    // Blocked storage or text that is not JSON: nothing usable is kept.
    return null
  }
}

/** Keeps `menu` as the last one this workspace was served. */
export function keepMenu(workspaceId: string, menu: MenuDocument): void {
  try {
    window.localStorage.setItem(keptMenuKey(workspaceId), JSON.stringify(menu))
  } catch {
    // Blocked or full storage: the menu still draws, it just isn't kept for the next visit.
  }
}

/** The workspace this browser last used (what apiClient names in X-Workspace-ID), or null. */
export function readActiveWorkspaceId(): string | null {
  try {
    return window.localStorage.getItem(ACTIVE_WORKSPACE_STORAGE_KEY)
  } catch {
    // Blocked storage: no workspace is remembered.
    return null
  }
}
