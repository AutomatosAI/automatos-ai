/**
 * PRD-288 Wave 1 — the words the Modules screen and a module's plain page show, and the small
 * pure rules behind them (§4.5, §9.3). Every sentence a person reads is here, once.
 */
import type { ModuleRow, ModuleState, ModuleStateFlag } from './types'

/** Settings › Modules, as the address names it (`/settings?tab=modules`). */
export const MODULES_SETTINGS_HREF = '/settings?tab=modules'

/** The badge of each state (§9.3 `state`). */
export const STATE_LABELS: Readonly<Record<ModuleState, string>> = {
  not_allowed: 'Not allowed',
  not_present: 'Not installed',
  off: 'Off',
  on: 'On',
  read_only: 'Read-only',
}

/** The Badge variant of each state: the variants the themes list already uses. */
export const STATE_BADGE_VARIANTS: Readonly<Record<ModuleState, 'default' | 'secondary' | 'outline'>> = {
  not_allowed: 'secondary',
  not_present: 'secondary',
  off: 'outline',
  on: 'default',
  read_only: 'outline',
}

/** The one action of each state (§4.5); read-only has none. */
export const ASK_FOR_IT = 'Ask for it'
export const REQUEST_INSTALL = 'Request install'
export const SWITCH_ON = 'Switch on'
export const SWITCH_OFF = 'Switch off'

export const NOT_REVIEWED = 'Not reviewed'
export const NO_MODULES = 'This install has no modules yet'
export const NO_MODULES_HINT = 'A module adds its own pages and tools to Automatos. Whoever runs this install adds them.'
export const MEMBERS_SEE_ONLY = 'A workspace owner or admin switches modules on and off.'
export const READ_ONLY_WORKS = 'Its pages can still be read. Its key can no longer write.'
export const SCOPES_CHANGED =
  'This module’s access changed in a newer version. Switch it off and on again to give its key the new access.'
export const CORE_VERSION_UNKNOWN =
  'This build of Automatos has no release number, so the version this module needs could not be checked.'

// ===== Ask for it =====
export const ASK_TITLE = 'Ask for this module'
export const ASK_NOTHING_SENT = 'Nothing is sent from here.'
export const ASK_NO_CONTACT = 'Ask whoever runs this Automatos install to allow it for this workspace.'
export const ASK_CONTACT_LEAD = 'To use this module in this workspace, ask:'

// ===== Switch on =====
export const SWITCH_ON_CONFIRM = 'Switch on'
export const SWITCH_ON_SCOPES_LEAD = 'Its key will be allowed to:'
export const SWITCH_ON_NO_SCOPES = 'This module asks for no access to this workspace, so no key is made for it.'
export const SWITCH_ON_PERMISSIONS = 'Permission keys'
export const SWITCH_ON_PARTS = 'Parts'
export const KEY_CREATED_TITLE = 'Module key created'
export const KEY_CREATED_NOTE = 'This key is for the module’s own service. It will not be shown again.'
export const SWITCHED_ON = 'Module switched on.'

// ===== Switch off =====
export const SWITCH_OFF_CONFIRM = 'Switch off'
export const SWITCH_OFF_NOTHING_DELETED = 'Nothing is deleted. Switching it on again makes a new key.'
export const SWITCHED_OFF = 'Module switched off.'

// ===== The plain page =====
export const UNKNOWN_MODULE = 'This module is not on this install'
export const UNKNOWN_MODULE_HINT = 'The address may be out of date, or the module was removed.'
export const OPEN_MODULES_SETTINGS = 'Open Settings › Modules'
export const NO_PARTS = 'This module lists no parts.'
export const PAGE_EYEBROW = 'Module'
export const PAGE_PARTS = 'What it has'
export const PAGE_NOT_YET = 'This module has no pages of its own yet. This page shows what it is and what it has.'
/** An address under the module that no page names, for a module that has pages. */
export const PAGE_NOT_HERE = 'This module has no page at this address. Its pages are:'
export const CANNOT_USE_LEAD = 'You can’t use this module here yet.'
/** A state is false but the server sent no sentence for it. */
export const NOT_READY_HERE = 'This module is not ready to use in this workspace.'
/** Present, allowed and on, but the caller's role holds none of its permission keys (D16). */
export const ROLE_HAS_NO_ACCESS = 'Your role in this workspace doesn’t give you access to this module.'

// ===== A built-in page (§10.4) =====
/** The manifest names the page, but this build ships no screen for it. */
export const PAGE_NOT_IN_BUILD = 'This page is not part of this build of Automatos.'
export const LOADING_PAGE = 'Loading page…'

/** What switching off stops: the menu entry always, the key when the module has one. */
export function switchOffSentence(row: Pick<ModuleRow, 'key' | 'scopes'>): string {
  const hasKey = row.key !== null || row.scopes.length > 0
  return hasKey
    ? 'Its menu entry goes away and its key stops working.'
    : 'Its menu entry goes away.'
}

/** The Task an install request filed, as a person reads it. */
export function installRequestedSentence(request: { readonly task_id: number; readonly number: string | null }): string {
  return `Install requested: Task ${request.number ?? request.task_id}.`
}

/**
 * The reason of the first state that is false, in the server's order: allowed, present, on. That is the
 * state the row's word names; the server also sends a reason for the later ones, which is noise here.
 * A blank reason gives none.
 */
export function falseReasons(row: Pick<ModuleRow, 'present' | 'allowed' | 'on'>): string[] {
  const flags: readonly ModuleStateFlag[] = [row.allowed, row.present, row.on]
  const first = flags.find((flag) => !flag.value)
  return first && typeof first.reason === 'string' && first.reason.trim() !== '' ? [first.reason] : []
}

/**
 * Why the caller can't use a module (`visible` false): the reason of the state that is false, or, when all
 * three hold, that their role holds none of its permission keys.
 */
export function notVisibleReasons(row: Pick<ModuleRow, 'present' | 'allowed' | 'on'>): string[] {
  if (row.present.value && row.allowed.value && row.on.value) return [ROLE_HAS_NO_ACCESS]
  const reasons = falseReasons(row)
  return reasons.length > 0 ? reasons : [NOT_READY_HERE]
}

/** True while the module's key holds other scopes than its manifest lists (§9.3 `scopes_match`). */
export function scopesChanged(row: Pick<ModuleRow, 'key'>): boolean {
  return row.key !== null && row.key.scopes_match === false
}

/** `<namespace>.<slug>`, the id the routes take, from the page's address. */
export function moduleIdOf(namespace: string, slug: string): string {
  return `${namespace}.${slug}`
}
