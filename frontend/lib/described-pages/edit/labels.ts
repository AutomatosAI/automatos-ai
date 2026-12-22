/**
 * PRD-288 Wave 3 (§11.6, §11.7) — every sentence the page editor, the comparison and the approval
 * notice show, once. Plain sentences, no jargon.
 */
import { MODULE_PAGE_COMPONENT_NAMES, type ModulePageComponentName } from '@/lib/a2ui/limits'

/** Where the page comes from (`data-testid="page-source"`). */
export const SOURCE_WORKSPACE = "Your workspace's version"
export const SOURCE_DEFAULT = "The module's default"

export const NEWER_DEFAULT = 'The module has a newer default for this page.'
export const LOCKED_SENTENCE = 'This page is locked by the module and cannot be changed.'
export const WAITING_BY_YOU = "Your change is waiting for another manager's approval."
export const WAITING_FOR_YOU = 'A change to this page is waiting for your approval.'
export const NEEDS_APPROVAL_NOTICE =
  'Another manager must approve this version before other people see it. Until then everyone sees the page as it is now.'
export const NOTE_PREFIX = 'Note: '

export const CHANGE_THIS_PAGE = 'Change this page'
export const COMPARE = 'Compare'
export const COMPARE_WITH_DEFAULT = 'Compare with the default'
export const BACK_TO_DEFAULT = 'Back to the default'
export const APPROVE = 'Approve'
export const REFUSE = 'Refuse'
export const SAVE_VERSION = 'Save this version'
export const CANCEL = 'Cancel'
export const CLOSE = 'Close'

export const EDITOR_TITLE = 'Change this page'
export const EDITOR_HINT =
  'You are changing the way this page shows the module’s records. Nothing is saved until you save this version.'
export const EMPTY_TEXT_SENTENCE = 'A heading, a paragraph or a tile label has no text. Write something or remove it before saving.'
export const NOTE_LABEL = 'Note (optional)'
export const NOTE_MAX_LENGTH = 500
export const ADD_TO_PAGE = 'Add to this page'
export const ADD_PLACEHOLDER = 'Choose what to add'
export const ADD_BUTTON = 'Add'
export const MOVE_UP = 'Move up'
export const MOVE_DOWN = 'Move down'
export const REMOVE = 'Remove'
export const ADD_TILE = 'Add a tile'
export const REMOVE_TILE = 'Remove tile'
export const COLUMNS_HEADING = 'Columns'
export const FILTERS_HEADING = 'Filters'
export const SORT_HEADING = 'Sort by'
export const SORT_NONE = 'Not sorted'
export const SORT_ASCENDING = 'Oldest or lowest first'
export const SORT_DESCENDING = 'Newest or highest first'
export const TILE_LABEL = 'Tile label'
export const TILE_TYPE = 'Counts'
export const TILE_ONLY_WHERE = 'Only where'
export const TILE_ANY_FIELD = 'Any record'
export const TILE_IS = 'is'
export const TILE_ANY_VALUE = 'Choose a value'
export const TEXT_LABEL = 'Text'
export const NOTHING_TO_ADD = 'This module has no record types to show.'

export const ADD_HEADING = 'A heading'
export const ADD_TEXT = 'A paragraph of text'
export const NEW_HEADING_TEXT = 'New heading'
export const NEW_TEXT_TEXT = 'New text'

export const BACK_TITLE = 'Go back to the default?'
export const BACK_DESCRIPTION =
  "This removes your workspace's version of the page. Everyone sees the module's default again. The earlier versions are kept."
export const BACK_CONFIRM = 'Go back to the default'

export const COMPARE_TITLE = 'What changed'
export const COMPARE_NOTHING = 'The two versions are the same.'
export const SHOW_DOCUMENTS = 'Show the two documents'
export const HIDE_DOCUMENTS = 'Hide the two documents'
export const COMPARE_FAILED = 'The comparison could not be loaded.'
export const COMPARE_LOADING = 'Loading the comparison'

export const CANNOT_REMOVE_ROOT = 'The top of the page cannot be removed.'
export const TOO_MANY_COMPONENTS = 'A page can hold at most 40 parts.'
export const NO_PLACE_TO_ADD = 'There is no room for another part at the top of this page.'

/** The words for each catalogue component, in plain language. */
export const COMPONENT_NAMES: Readonly<Record<ModulePageComponentName, string>> = {
  Stack: 'The page layout',
  Columns: 'Side-by-side columns',
  Heading: 'A heading',
  Text: 'A paragraph of text',
  Section: 'A section',
  Stat: 'A figure',
  Chart: 'A chart',
  Table: 'A table',
  List: 'A list',
  Progress: 'A figure against its target',
  Tiles: 'The tiles',
  RecordList: 'The list',
  Record: 'One record',
  RecordForm: 'A form',
  Timeline: 'A timeline',
  Button: 'A button',
}

const KNOWN_PROPS: Readonly<Record<string, string>> = {
  columns: 'columns',
  filters: 'filters',
  sort: 'sort order',
  where: 'conditions',
  tiles: 'tiles',
  text: 'text',
  children: 'order of the parts',
  type: 'record type',
  fields: 'fields',
  open: 'link to a record',
  create: 'link to a new record',
  of: 'link to a parent record',
  label: 'label',
  action: 'action',
  then: 'next page',
  at: 'date field',
  title: 'title field',
  body: 'body field',
  component: 'kind of part',
}

export function propName(name: string): string {
  return KNOWN_PROPS[name] ?? name
}

export const CHANGE_WORDS: Readonly<Record<'added' | 'removed' | 'changed', string>> = {
  added: 'added',
  removed: 'removed',
  changed: 'changed',
}

/** "columns and filters" from a list of property names. */
export function joinWords(words: readonly string[]): string {
  if (words.length <= 1) return words.join('')
  return `${words.slice(0, -1).join(', ')} and ${words[words.length - 1]}`
}

/** The tile count sentence of an editor row: "Tile 2 of 3". */
export function tileTitle(index: number, total: number): string {
  return `Tile ${index + 1} of ${total}`
}

export function capReached(what: string, max: number): string {
  return `${what}: at most ${max}.`
}

export const NOT_ON_PAGE = 'That part is not on this page.'
export const CANNOT_MOVE_ROOT = 'The top of the page cannot be moved.'
export const NOT_A_LIST = 'Only a list has columns, filters and a sort.'
export const NOT_TILES = 'Only the tiles have tiles to change.'
export const NO_SUCH_TILE = 'That tile is not there.'
export const COLUMNS_RANGE = 'A list shows 1 to 8 columns.'
export const FILTERS_RANGE = 'A list has at most 6 filters.'
export const TILES_RANGE = 'The tiles hold 1 to 8 tiles.'

/** Why a container's part cannot be removed: the catalogue keeps a minimum. */
export function tooFewParts(containerName: string, min: number): string {
  return `${containerName} needs at least ${min} ${min === 1 ? 'part' : 'parts'}, so this one stays.`
}

export const RECORDS_UNAVAILABLE = 'The module’s record types could not be read, so this part cannot be changed here.'
export const SORT_BY_ADDED = 'Date added'
export const NO_SORT_VALUE = ''

export function addListOption(typeLabel: string): string {
  return `A list of ${typeLabel}`
}

export function addTilesOption(typeLabel: string): string {
  return `A count of ${typeLabel}`
}

export function partTitle(componentName: string, id: string): string {
  return `${componentName} (${id})`
}

/** The page's name for a part of the catalogue; the name itself for one this build does not know. */
export function componentWords(name: string): string {
  const known = MODULE_PAGE_COMPONENT_NAMES.find((candidate) => candidate === name)
  return known === undefined ? name : COMPONENT_NAMES[known]
}
