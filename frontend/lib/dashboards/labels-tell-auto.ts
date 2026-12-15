/**
 * PRD-300, the "Tell Auto" bar (11 Dec 2026) — the words of the bar pinned to a dashboard: the field, the tiles
 * attached, the answer card, Earlier, the marks, the errors, the save band, the example chips, and what the page says
 * to Auto for several tiles. Split from ./labels.ts, which holds every other dashboard sentence; the same rules hold
 * (plain words, British spelling, a sentence with a name in it is a function).
 */
import { SOURCE_SEPARATOR } from './labels'

export const TELL_AUTO = 'Tell Auto what to change'
export const TELL_AUTO_REGION = 'Tell Auto'
export const TELL_AUTO_NEXT = 'Say the next change. The open one is kept first.'
export const PICK_A_TILE = 'Click a tile to attach it'
export const SEND_HINT = 'Enter to send · Shift+Enter for a new line'
export const STOP_HINT = 'Esc to stop'
export const ATTACH_A_TILE = 'Attach a tile'
export const ATTACHED_TO_AUTO = 'Attached to Auto'
export const ASK_AUTO_ABOUT_TILE = 'Ask Auto about this tile'
/** A tile chip's remove button: "Detach Orders this week". */
export function detachTile(label: string): string {
  return `Detach ${label}`
}
/** "Earlier · 3". */
export function earlierCount(count: number): string {
  return `Earlier${SOURCE_SEPARATOR}${count}`
}
export const EARLIER_TITLE = 'Earlier in this version'
export const EARLIER_LINE = 'Choose one to put its sentence back in the box. This list clears when you save or discard.'
export const YOU_SAID = 'You'
export const AUTO_ANSWER = "Auto's answer"
export const KEEP = 'Keep'
export const UNDO = 'Undo'
export const DISMISS = 'Dismiss'
export const TRY_AGAIN = 'Try again'
export const EDIT_MY_SENTENCE = 'Edit my sentence'
export const MARK_CHANGING = 'Changing'
export const MARK_CHANGED = 'Changed'
export const MARK_NEW = 'New'
export const MARK_LEAVING = 'Leaving'
export const ADDED_NOT_SAVED = 'Added, not saved'
export const NOT_SAVED_YET = 'Not saved yet'
export const STOPPED_NOTHING_CHANGED = 'Stopped. Nothing changed.'
export const AUTO_UNREACHABLE = 'I could not be reached, so nothing changed.'
export const PROVIDER_DECLINED = 'The AI provider declined this request, so nothing changed. Try rewording it.'
export const SENTENCE_STILL_THERE = 'Your sentence is still in the box.'
export const NOTHING_SENT = 'Nothing was sent to your dashboard.'
export const AS_IT_WAS = 'Your dashboard is as it was.'
/** What the answer card reads out with Auto's sentence: "3 tiles changed". */
export function tilesTouched(count: number): string {
  return count === 1 ? '1 tile changed' : `${count} tiles changed`
}
/** The band: "4 changes kept, not saved". */
export function keptChanges(count: number): string {
  return count === 1 ? '1 change kept, not saved' : `${count} changes kept, not saved`
}
export const MANAGER_APPROVES = 'A manager approves this version before others see it.'
/** What became of a sentence, in the Earlier list. */
export function keptTiles(count: number): string {
  return `Kept${SOURCE_SEPARATOR}${count === 1 ? '1 tile' : `${count} tiles`}`
}
export const FATE_WORDS = {
  working: 'Working',
  open: 'Not kept yet',
  undone: 'Undone',
  stopped: 'Stopped',
  no_change: 'No change',
  unreachable: 'Not sent',
  refused: 'Declined',
  failed: 'Failed',
} as const
export const DISCARD_CHANGES_TITLE = 'Discard these changes?'
export const DISCARD_CHANGES_LINE = 'Nothing you kept is saved. The dashboard goes back to its saved version.'
export const DISCARD_DRAFT_TITLE = 'Discard this draft?'
export const DISCARD_DRAFT_LINE = 'Nothing is saved. The draft and what you said about it are gone.'
export const UNTITLED_DASHBOARD = 'Untitled dashboard'
export const NO_TILES_YET = 'No tiles yet'
export const DESCRIBE_THIS = 'Describe this dashboard'
export const DESCRIBE_THIS_LINE =
  'Say what it should show. I will draft the tiles from your workspace and connected apps. Nothing is saved until you press Save.'
/** What the page says to Auto for a change to several tiles of an open dashboard. */
export function askToChangeTiles(title: string, id: string, labels: readonly string[], sentence: string): string {
  const named = labels.map((label) => `"${label}"`)
  const list = `${named.slice(0, -1).join(', ')} and ${named[named.length - 1]}`
  return `On the dashboard "${title}" (${id}), change the tiles ${list}: ${sentence}`
}
/** The example chips' label: where they come from. */
export function ideasForTile(label: string): string {
  return `For ${label}`
}
export const IDEAS_FROM_DASHBOARD = 'Ideas from this dashboard'
export const IDEAS_FROM_APPS = 'Ideas from your connected apps'
/** Common changes for an attached tile, by its kind. */
export const TILE_IDEAS: Readonly<Record<'Stat' | 'Chart' | 'Table' | 'List' | 'Progress', readonly string[]>> = {
  Chart: ['Compare to last period', 'Show by week', 'Show by month', 'Show as a table'],
  Table: ['Show the top 5 only', 'Add a column'],
  Stat: ['Compare to last period', 'Add a target'],
  List: ['Show the top 5 only'],
  Progress: ['Compare to last period'],
}
/** Ideas for a whole dashboard, by a kind of tile it holds. */
export const KIND_IDEAS: Readonly<Record<'Stat' | 'Chart' | 'Table' | 'List' | 'Progress', string>> = {
  Chart: 'Show the charts by week',
  Stat: 'Compare the figures to last period',
  Table: 'Show the top 5 rows only',
  List: 'Show only what needs attention',
  Progress: 'Add a target to each figure',
}
/** An idea for an app the workspace has that the dashboard does not show yet: "Add a tile from Shop". */
export function ideaFromApp(app: string): string {
  return `Add a tile from ${app}`
}
/** An idea for a new dashboard from a connected app: "What changed in Shop this week". */
export function newIdeaFromApp(app: string): string {
  return `What changed in ${app} this week`
}
/** An idea for a connected telemetry datasource the dashboard does not read yet. */
export function ideaFromDatasource(name: string): string {
  return `Add live metrics from ${name}`
}
/** An idea for a new dashboard from a connected telemetry datasource. */
export function newIdeaFromDatasource(name: string): string {
  return `Live health and latency from ${name}`
}
