/**
 * PRD-288 §11.7 — every sentence a person reads on a described page, in one place.
 */

/** A page answer the browser cannot read: the whole page is refused, never half drawn (§11.7). */
export const DOCUMENT_REFUSED = 'This page cannot be shown: its description is not one this version of Automatos can read.'
export const UNREADABLE_RECORDS = "This module's records could not be read. Try again."
export const UNREADABLE_RECORD_PAGE = 'These records could not be read. Try again.'
export const UNREADABLE_RECORD = 'This record could not be read. Try again.'
export const UNREADABLE_COUNT = 'This count could not be read. Try again.'
export const UNREADABLE_COMPARISON = 'This comparison could not be read. Try again.'
export const UNREADABLE_EXPORT = "This part of the module's records could not be read. Try again."
export const UNSAFE_PATH_SEGMENT = 'This asks for something whose name cannot be part of an address.'
export const UNREADABLE_DELETED = 'The answer to deleting the records could not be read. Look at the records again.'

export const LOADING_DESCRIBED_PAGE = 'Loading page…'
export const LOADING_RECORDS = 'Loading records…'
export const LOADING_RECORD = 'Loading the record…'

/** A value there is none of, and a count that could not be read: never a made-up 0. */
export const NO_VALUE = '—'
export const HIDDEN_FROM_YOU = 'Hidden from you'
export const YES = 'Yes'
export const NO = 'No'
export const ANY = 'Any'
/** The first option of a choice that may be left empty. */
export const NO_CHOICE = ''
export const CHOOSE_RECORD = 'Choose a record'
/** Who made a record (a `maker` field, PRD-290 US-204), when no name of theirs reaches this reader. */
export const MADE_BY_MODULE = 'the module'
export const UNNAMED_PERSON = 'Someone'
export const UNNAMED_AGENT = 'An agent'
/** A `room` field (PRD-297 US-103) shown to a non-member, or a member's untitled room. */
export const A_ROOM = 'A room'
export const UNNAMED_ROOM = 'Untitled room'

export const NO_RECORDS = 'There is nothing here yet.'
export const NO_ENTRIES = 'Nothing has happened here yet.'
export const NO_RECORD_IN_ADDRESS = 'Open a record to see it here.'
export const OPEN_A_RECORD_FIRST = 'Open a record to see what belongs to it.'
export const CANNOT_READ_TYPE = 'Your role cannot see these records.'
export const CANNOT_CHANGE_TYPE = 'Your role cannot change these records.'
export const NOT_WRITABLE = 'Nothing can be changed here right now.'

export const NEXT_PAGE = 'Next'
export const PREVIOUS_PAGE = 'Back'
export const SAVE = 'Save'
export const SAVING = 'Saving…'
export const SAVED = 'Saved.'
export const CANCEL = 'Cancel'
export const ACTION_NEEDS_RECORD = 'Open a record to use this.'

/** A page message the renderer refuses (PRD-300 US-221): the page is not drawn, half or whole. */
export const PAGE_SURFACE_REFUSED = 'This page cannot be shown: this version of Automatos cannot draw how it is laid out.'
/** A button raised something the page's host does not do (PRD-300 US-221). */
export const UNKNOWN_BUTTON_EVENT = 'This button asks for something this page cannot do.'
/** A button's action cannot run on this record now: the role, the module's writes or the record stops it. */
export const ACTION_NOT_NOW = 'This action cannot be run on this record now.'
/** A button opens a room or a ticket this viewer may not open for this record, or nothing at all. */
export const NOTHING_TO_OPEN = 'This button opens nothing for this record.'

export function unknownPageSentence(pageId: string): string {
  return `This button opens a page the module does not have: ${pageId}.`
}

/** The link a list shows to its `create` page. */
export function newRecordLabel(typeLabel: string): string {
  return `New ${typeLabel}`
}

export function unknownTypeSentence(name: string): string {
  return `This part of the page names a record type the module does not have: ${name}.`
}

export function unknownActionSentence(name: string): string {
  return `This button names an action the module does not have: ${name}.`
}

/** A record an agent made for a person: "Kube for Ana Silva". */
export function agentForPerson(agent: string, person: string): string {
  return `${agent} for ${person}`
}

/** What an action asks first when the module gives it no sentence of its own. */
export function actionConfirmSentence(label: string): string {
  return `Do "${label}" to this record?`
}

export function actionDoneSentence(label: string): string {
  return `Done: ${label}.`
}
