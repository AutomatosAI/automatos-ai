/**
 * PRD-293 US-406 — the words of Settings → Modules that the section itself owns: its cards, its side column and
 * an opened module. The words of each module action (Switch on, Ask for it, Add a module…) stay in
 * `lib/modules/labels.ts`, which the module's own page shares.
 */
import type { ModuleState } from '@/lib/modules/types'

/** The query parameter a module is opened in place under (`/settings/modules?open=<id>`). */
export const OPEN_PARAM = 'open'

/** What keeps working while the list could not be read. */
export const FAILED_DETAIL = 'Your modules are unchanged and keep working.'

/** The list's cards, one per kind of state; a card with no module is not drawn. */
type ModuleGroupId ='in_use' | 'ready' | 'not_here'

export interface ModuleGroupWords {
  readonly id: ModuleGroupId
  readonly title: string
  readonly description: string
  readonly states: readonly ModuleState[]
}

export const MODULE_GROUPS: readonly ModuleGroupWords[] = [
  {
    id: 'in_use',
    title: 'In this workspace',
    description: 'Modules switched on here.',
    states: ['on', 'read_only'],
  },
  {
    id: 'ready',
    title: 'Ready to switch on',
    description: 'On this install and allowed for this workspace.',
    states: ['off'],
  },
  {
    id: 'not_here',
    title: 'Not available here yet',
    description: 'Not allowed for this workspace, or not on this install yet.',
    states: ['not_allowed', 'not_present'],
  },
]

/** The one card of an install with no module. */
export const EMPTY_TITLE = 'Modules'

// ===== The side column of the list =====
export const WHO_DECIDES_TITLE = 'Who decides'
export const WHO_DECIDES_LINE =
  'Whoever runs this install adds modules; a workspace owner or admin switches them on for this workspace.'
export const IN_USE_TITLE = 'In use'

/** "2 of 5 modules are on in this workspace." */
export function inUseLine(on: number, total: number): string {
  return `${on} of ${total} ${total === 1 ? 'module is' : 'modules are'} on in this workspace.`
}

// ===== The operator's card =====
export const INSTALL_CARD_LINE =
  'A module package reaches every workspace on this install. Each workspace then switches it on for itself.'
export const ADD_MODULE_ROW_HELP = 'Choose a module package file to add a module, or to replace the package one has.'

// ===== A module opened in place =====
export const BACK_TO_LIST = 'Modules'
export const STATE_CARD_TITLE = 'Its state here'
export const STATE_CARD_LINE = 'Whether this workspace can use it, and why.'
export const NOTHING_TO_ADD = 'Nothing more to say about its state.'
export const NEWER_DEFAULTS_TITLE = 'Newer defaults'
/** On a manager's list row: how many of the module's copies have a newer default. */
export function newerDefaultsFlag(count: number): string {
  return count === 1 ? 'Newer default' : `${count} newer defaults`
}
export const NEWER_DEFAULTS_LINE = 'Copies in this workspace whose module ships a newer default. Your copy is kept until you replace it.'
export const ROOM_CREWS_TITLE = 'Room crews'
export const ROOM_CREWS_LINE = 'Choose which agents join a new room of each kind this module brings. Adding an agent also lets it work with this module.'

export const FACTS_TITLE = 'Facts'
export const PUBLISHER_LABEL = 'Publisher'
export const VERSION_LABEL = 'Version'
export const REVIEW_LABEL = 'Package'
export const REVIEWED = 'Reviewed'
export const KEY_LABEL = 'Its key'
export const PREVIOUS_KEY_LABEL = 'Previous key'
export const NO_KEY = 'None'

// ===== Its records =====
export const RECORDS_TITLE = 'Records'
export const RECORDS_LINE = 'Download every record this module keeps in this workspace, as one file.'
export const DELETE_ACTION_LINE = 'Deletes every record this module keeps in this workspace. Only the owner can, after an export.'
export const DELETE_TICK = 'I understand that the records are deleted and cannot be brought back.'

/** The one change the delete's confirm lists. */
export function deleteChange(moduleName: string): string {
  return `Every record ${moduleName} keeps in this workspace is deleted.`
}
