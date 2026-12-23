/**
 * PRD-288 Wave 1 — the words the Modules screen and a module's plain page show, and the small
 * pure rules behind them (§4.5, §9.3). Every sentence a person reads is here, once.
 */
import type {
  ModuleAllowedBasis, ModuleBrought, ModuleBroughtKind, ModuleNewerDefault, ModuleRow, ModuleState, ModuleStateFlag,
} from './types'
import { settingsSectionHref } from '@/lib/settings/sections'

/** Settings › Modules, at its own address (`/settings/modules`, PRD-293 §4.3). */
export const MODULES_SETTINGS_HREF = settingsSectionHref('modules')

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
export const ROTATE_KEY = 'Rotate key'
export const REVOKE_PREVIOUS_KEY = 'Revoke previous key'

export const NOT_REVIEWED = 'Not reviewed'
export const NO_MODULES = 'This install has no modules yet'
export const NO_MODULES_HINT = 'A module adds its own pages and tools to Automatos. Whoever runs this install adds them.'
export const MEMBERS_SEE_ONLY = 'A workspace owner or admin switches modules on and off.'
export const READ_ONLY_WORKS = 'Its pages can still be read. Its key can no longer write.'
export const SCOPES_CHANGED =
  'This module’s access changed in a newer version. Rotate its key to give it the new access without downtime.'
export const CORE_VERSION_UNKNOWN =
  'This build of Automatos has no release number, so the version this module needs could not be checked.'

/** Why a module is allowed (PRD-290 §5.1), shown under its badges. */
export const ALLOWED_BASIS_LABELS: Readonly<Record<ModuleAllowedBasis, string>> = {
  provider: 'Allowed by this install’s module provider.',
  plan: 'Allowed by this workspace’s plan.',
  operator: 'Allowed by this install’s operator.',
  data_only: 'Allowed because it is made only of data parts.',
}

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
export const KEY_ROTATED_TITLE = 'Module key rotated'
export const KEY_ROTATED_NOTE =
  'Copy the new key now — it will not be shown again. The previous key stays active for 24 hours unless you revoke it sooner.'
export const ROTATE_KEY_CONFIRM = 'Rotate key'
export const REVOKE_PREVIOUS_KEY_CONFIRM = 'Revoke previous key'
export const PREVIOUS_KEY_REVOKED = 'Previous key revoked.'
export const PREVIOUS_KEY_STILL_ACTIVE = 'Still active until revoked.'
export const ROTATE_KEY_SCOPES_NOTE = 'The new key will hold the module’s current scopes.'
export const SWITCHED_ON = 'Module switched on.'
// PRD-290 §5.2 — what switching on adds, shown first.
export const SWITCH_ON_BRINGS_LEAD = 'Switching it on adds to this workspace:'
export const BROUGHT_KIND_LABELS: Readonly<Record<ModuleBroughtKind, string>> = {
  agent: 'Agent',
  playbook: 'Playbook',
  skill: 'Skill',
}
export const BROUGHT_OWN_PROMPT = 'Has its own prompt'
export const BROUGHT_GIVES_TO_AUTO = 'Gives this skill to Auto'

/**
 * What one brought item carries, as plain lines under its name (PRD-290 §5.2): an agent's apps, plugins, persona
 * and its own prompt; a skill's agents and whether it is given to Auto. A Playbook, and a row from an older
 * server, carry none.
 */
export function broughtDetails(item: ModuleBrought): string[] {
  if (item.kind === 'agent') {
    return [
      ...((item.apps ?? []).length ? [`Apps: ${(item.apps ?? []).join(', ')}`] : []),
      ...((item.plugins ?? []).length ? [`Plugins: ${(item.plugins ?? []).join(', ')}`] : []),
      ...(item.persona ? [`Persona: ${item.persona}`] : []),
      ...(item.own_prompt ? [BROUGHT_OWN_PROMPT] : []),
    ]
  }
  if (item.kind === 'skill') {
    return [
      ...((item.given_to ?? []).length ? [`Given to: ${(item.given_to ?? []).join(', ')}`] : []),
      ...(item.gives_to_auto ? [BROUGHT_GIVES_TO_AUTO] : []),
    ]
  }
  return []
}

// ===== Switch off =====
export const SWITCH_OFF_CONFIRM = 'Switch off'
export const SWITCH_OFF_NOTHING_DELETED = 'Nothing is deleted. Switching it on again makes a new key.'
export const SWITCHED_OFF = 'Module switched off.'
export const SWITCH_OFF_PAUSES = 'Its agents and Playbooks in this workspace are paused until it is switched on again.'

// ===== A newer default (PRD-290 US-103) =====
export const REPLACE_DEFAULT = 'Replace with the default'
export const DEFAULT_REPLACED = 'Replaced with the newer default.'
export const COMPARE_CURRENT = 'Your copy'
export const COMPARE_DEFAULT = 'Newer default'
export const ONLY_VERSION_DIFFERS = 'Only its version differs.'

// ===== Add a module (a system admin, PRD-288 D24: PUT /api/modules/{id}/package) =====
export const ADD_MODULE = 'Add a module'
export const ADD_MODULE_LEAD =
  'Choose a module package file. It adds the module to this whole install, or replaces the package it has.'
export const ADD_MODULE_CONFIRM = 'Add module'
export const ADD_MODULE_SENDING = 'Adding…'
export const CHOOSE_PACKAGE_FILE = 'Choose package file'
export const CHOOSE_ANOTHER_FILE = 'Choose another file'
export const PACKAGE_FILE_ACCEPT = '.json,application/json'
export const PACKAGE_NOT_SIGNED = 'This package is not signed.'
export const SERVICES_INSTALLED = 'Services installed'
export const SERVICES_INSTALLED_HINT = 'This module runs its own services. Tick this once they run on this install.'
export const MODULE_ADDED = 'Module added.'
// A file refused in the browser, before anything is sent.
export const PACKAGE_UNREADABLE = 'This file could not be read. Try again.'
export const PACKAGE_NOT_JSON = 'This file is not a module package: it is not JSON.'
export const PACKAGE_EMPTY = 'This file is empty. Choose a module package file.'
export const PACKAGE_TOO_BIG = 'This file is larger than a module package can be. Check it is a module package file.'
/** A 422 from the request's own checks (a list, not the package check's sentence) that names nothing readable. */
export const PACKAGE_REQUEST_REFUSED = 'The server could not read this package. Check the file and try again.'
export const PACKAGE_NOT_OBJECT = 'This file is not a module package: it needs a manifest, its files and its signature.'
export const PACKAGE_NO_MANIFEST = 'This package has no manifest.'
export const PACKAGE_NO_MODULE_ID = 'This package’s manifest names no module id (module.id).'
export const PACKAGE_BAD_FILES = 'This package’s files must each be a path with its text.'
export const PACKAGE_BAD_SIGNATURE = 'This package’s signature must be an object, or left out.'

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

/** True when this module uses a service key (either has an active key or declares server-key scopes). */
export function hasServiceKey(row: Pick<ModuleRow, 'key' | 'scopes'>): boolean {
  return row.key !== null || row.scopes.length > 0
}

function formatOverlapExpiry(iso: string | null | undefined): string | null {
  if (!iso) return null
  const moment = new Date(iso)
  if (Number.isNaN(moment.getTime())) return null
  return moment.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

/** Confirmation sentence before rotating an enabled module's service key. */
export function rotateKeySentence(row: Pick<ModuleRow, 'key'>): string {
  if (!row.key) {
    return 'A new service key will be created and shown once without switching the module off.'
  }
  if (row.key.previous) {
    if (row.key.scopes_match === false) {
      return `A new service key with the module’s current scopes will be created and shown once, replacing the pending key (${row.key.prefix}). The previous key (${row.key.previous.prefix}) remains active until it expires or is revoked.`
    }
    return `A new service key will be created and shown once, replacing the pending key (${row.key.prefix}). The live previous key (${row.key.previous.prefix}) stays active so running services keep working.`
  }
  if (row.key.scopes_match === false) {
    return `A new service key with the module’s current scopes will be created and shown once. The current key (${row.key.prefix}) stays active for 24 hours unless revoked sooner, though requests using scopes that were removed are already refused.`
  }
  return `A new service key will be created and shown once. The current key (${row.key.prefix}) stays active for 24 hours (or until you revoke it) so running services keep working while you update your secret store.`
}

/** Guidance when rotating again while a previous overlap key is still active. */
export function rotateReplacesPreviousSentence(currentPrefix: string): string {
  return `If your services already use ${currentPrefix}, revoke the previous key first before rotating again.`
}

/** Confirmation sentence before revoking a module's previous overlap key. */
export function revokePreviousKeySentence(
  previousPrefix: string,
  currentPrefix: string,
  expiresAt?: string | null,
): string {
  const formatted = formatOverlapExpiry(expiresAt)
  if (formatted) {
    return `The previous key (${previousPrefix}) will stop working immediately instead of expiring automatically on ${formatted}. The current key (${currentPrefix}) keeps working.`
  }
  return `The previous key (${previousPrefix}) will stop working immediately. The current key (${currentPrefix}) keeps working.`
}

/** Inline overlap status shown next to the previous key prefix in the list view. */
export function previousKeyActiveLine(previousPrefix: string, expiresAt?: string | null): string {
  const formatted = formatOverlapExpiry(expiresAt)
  return formatted
    ? `Previous key ${previousPrefix} expires ${formatted} (or revoke immediately).`
    : `Previous key ${previousPrefix} is still active.`
}

/** Overlap status line shown in the opened module's Facts card. */
export function previousKeyStatusLine(expiresAt?: string | null): string {
  const formatted = formatOverlapExpiry(expiresAt)
  return formatted
    ? `Expires automatically ${formatted}, or revoke it immediately.`
    : PREVIOUS_KEY_STILL_ACTIVE
}

/** What switching off stops: the menu entry always, the key when the module has one. */
export function switchOffSentence(row: Pick<ModuleRow, 'key' | 'scopes'>): string {
  const hasKey = row.key !== null || row.scopes.length > 0
  return hasKey
    ? 'Its menu entry goes away and its key stops working.'
    : 'Its menu entry goes away.'
}

/** The Task an install request filed, as a person reads it. */
export function installRequestedSentence(request: { readonly task_id: number; readonly number: string | null }): string {
  return `Install requested: Ticket ${request.number ?? request.task_id}.`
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

/** Why the module is allowed, in plain words; null while it is not allowed or the server gave no reason. */
export function allowedBasisSentence(row: Pick<ModuleRow, 'allowed'>): string | null {
  const basis = row.allowed.value ? row.allowed.basis : null
  return basis ? (ALLOWED_BASIS_LABELS[basis] ?? null) : null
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

/** The sentence over a copy with a newer default: which copy, the two versions, and that it is kept. */
export function newerDefaultSentence(
  newer: Pick<ModuleNewerDefault, 'kind' | 'copy_name' | 'copy_version' | 'new_version'>,
): string {
  const kind = BROUGHT_KIND_LABELS[newer.kind]
  const from = newer.copy_version ?? 'unknown'
  const to = newer.new_version ?? 'unknown'
  return `${kind} “${newer.copy_name}” has a newer default in this module (${from} → ${to}). Your copy is kept until you replace it.`
}

/** True when switching the module on adds agents or Playbooks, which switching it off pauses. */
export function pausesWhenOff(row: Pick<ModuleRow, 'brings'>): boolean {
  return (row.brings ?? []).some((item) => item.kind === 'agent' || item.kind === 'playbook')
}

/** PRD-297 US-202 — plain sentence while a module's tool pack is waiting for a workspace credential. */
export function packsWaitingCredentialSentence(
  packs: ModuleRow['packs_waiting_credential'],
): string | null {
  if (!packs || packs.length === 0) return null
  if (packs.length === 1) {
    const label = packs[0].title || packs[0].name
    return `Tool pack “${label}” is waiting for a credential before agents can use it.`
  }
  const names = packs.map((pack) => pack.title || pack.name).join(', ')
  return `${packs.length} tool packs (${names}) are waiting for a credential before agents can use them.`
}
