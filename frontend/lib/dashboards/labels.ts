/**
 * PRD-300 Wave 2 (US-209) — every sentence a person reads about dashboards, once. The words are the design
 * brief's, word for word; a sentence the page family already has is imported from it (re-exported here, so a
 * screen imports every dashboard sentence from this one file). A sentence with a name in it is a function.
 * Plain words, British spelling, no exclamation marks. Never "widget", "feed", "query", "document" or "component".
 */
import type { ChartKind, DashboardComponentName, GoodDirection, StatusTone } from '@/lib/a2ui/limits'
import type { VersionStatus } from './types'

export {
  APPROVE,
  CANCEL,
  CLOSE,
  COMPARE,
  COMPARE_FAILED,
  COMPARE_LOADING,
  COMPARE_NOTHING,
  COMPARE_TITLE,
  MOVE_DOWN,
  MOVE_UP,
  NOTE_LABEL,
  NOTE_MAX_LENGTH,
  NOTE_PREFIX,
  REFUSE,
  REMOVE,
  SAVE_VERSION,
  WAITING_BY_YOU,
  ADD_BUTTON,
  ADD_PLACEHOLDER,
  ADD_HEADING,
  ADD_TEXT,
  NEW_HEADING_TEXT,
  NEW_TEXT_TEXT,
  joinWords,
} from '@/lib/described-pages/edit/labels'

// ===== Names and the menu =====
export const DASHBOARDS = 'Dashboards'
export const MADE_BY_AUTO = 'Made by Auto'
export const LIVE = 'live'
export const AUTOMATOS_SOURCE = 'Automatos'
/** A tile whose stored source no longer passes its check: nothing is read for it until a manager changes it. */
export const UNCHECKED_SOURCE = 'Source no longer allowed'
export const UNCHECKED_PROMISE = 'Nothing is read for this tile until its source is changed.'
export const SOURCE_SEPARATOR = ' · '

// ===== Who can see it =====
export const MANAGERS_ONLY = 'Managers only'
export const MANAGERS_ONLY_LINE = 'Only owners and admins can open it.'
export function everyoneIn(workspace: string): string {
  return `Everyone in ${workspace}`
}
export function everyoneInLine(workspace: string): string {
  return `Everyone in ${workspace} can open it. Only owners and admins can change it.`
}
export const WHO_CAN_SEE = 'Who can see it'

// ===== The Dashboards page =====
export const WHAT_TO_SEE = 'What do you want to see?'
export const WHAT_SHOULD_CHANGE = 'What should change?'
export const START_FROM_CONNECTED = 'Start from what is connected'
export const CONNECT_AN_APP = 'Connect an app to see its numbers here'
export const OPEN_TOOLS = 'Open Tools'
export const NOTHING_SHARED = 'No dashboards have been shared with everyone yet.'
export const CHANGE_WAITING = 'A change is waiting for approval'
export const WAITING_FOR_APPROVAL = 'Waiting for approval'
export const LOADING_DASHBOARDS = 'Loading dashboards…'
export const LOADING_DASHBOARD = 'Loading the dashboard…'
/** A starting point whose app is not connected: "Support queue. Connect Zendesk to add it." */
export function starterClosed(title: string, apps: readonly string[]): string {
  return `${title}. Connect ${apps.join(' and ')} to add it.`
}

// ===== Describing, and the draft =====
export const DRAFT_BAND = 'Draft. Nothing is saved yet.'
export const SAVE_DASHBOARD = 'Save this dashboard'
export const DISCARD = 'Discard'
export const SAVED = 'Saved.'
export const SAVED_WAITING = 'Saved. Another manager must approve this version before other people see it.'
export const AUTO_WORKING = 'Auto is working on it'
/** What Auto is doing now: "Trying Shopify · List orders". */
export function trying(what: string): string {
  return `Trying ${what}`
}
export const DESCRIBE_FAILED = 'Auto could not be reached. Try again.'
export const DESCRIBE_STOPPED = 'Stopped. Nothing is saved.'
export const DRAFT_UNREADABLE = "Auto's draft could not be read. Ask Auto again."
export const NO_DRAFT = 'Auto answered without a dashboard. Say a little more about what you want to see.'
/** What the page says to Auto for a new dashboard (./describe.ts): the person's sentence, as a request. */
export function askForDashboard(sentence: string): string {
  return `Draft a dashboard: ${sentence}`
}
/** What the page says to Auto for a change to an open dashboard, naming it by its title and id. */
export function askToChangeDashboard(title: string, id: string, sentence: string): string {
  return `Change the dashboard "${title}" (${id}): ${sentence}`
}
/** What the page says to Auto for a change to one tile of an open dashboard. */
export function askToChangeTile(title: string, id: string, label: string, sentence: string): string {
  return `On the dashboard "${title}" (${id}), change the tile "${label}": ${sentence}`
}
export const QUICK_WEEKLY = 'Weekly'
export const QUICK_MONTHLY = 'Monthly'
export const QUICK_AS_TABLE = 'As a table'
export const QUICK_REMOVE = 'Remove'

// ===== A dashboard, open =====
export const REFRESH = 'Refresh'
export const REFRESHING = 'Refreshing'
export const REFRESHED_JUST_NOW = 'Refreshed just now'
export const CHANGE_THIS_DASHBOARD = 'Change this dashboard'
export const HISTORY = 'History'
export const DELETE = 'Delete'
export const DELETED_WITH_IT = 'Its versions and stored figures are deleted with it.'
export const HOW_THIS_IS_MADE = 'How this is made'
export const CHANGE = 'Change'
/** "Refreshed 2 min ago". */
export function refreshedAgo(when: string): string {
  return `Refreshed ${when}`
}
/** "Refreshes hourly", "Refreshes every 5 minutes". */
export function refreshes(every: string): string {
  return `Refreshes ${every}`
}
/** A tile's source line: "Shopify · List orders · refreshed 2 min ago", "Automatos · Board · live". */
export function sourceLine(parts: readonly string[]): string {
  return parts.join(SOURCE_SEPARATOR)
}
export function refreshedLower(when: string): string {
  return `refreshed ${when}`
}
export function deleteTitle(title: string): string {
  return `Delete ${title}?`
}
/** A refresh asked again inside a minute (429): how long to wait. */
export function refreshAgainIn(seconds: number): string {
  return seconds === 1 ? 'You can refresh again in 1 second.' : `You can refresh again in ${seconds} seconds.`
}

// ===== A tile's states (design brief, Part 1) =====
export const WAITING_FIRST_FIGURES = 'Waiting for the first figures.'
export const NOTHING_TO_SHOW = 'There is nothing to show yet.'
export function partialLine(app: string | null): string {
  return `This may not be everything: ${app ?? 'the source'} returned the first part only.`
}
export function lastRefreshed(when: string): string {
  return `Last refreshed ${when}`
}
export const FAILED_LINE = 'These figures could not be loaded.'
export function lastTried(when: string): string {
  return `Last tried ${when}.`
}
export function connectToSee(app: string): string {
  return `Connect ${app} to see this.`
}
export function connectApp(app: string): string {
  return `Connect ${app}`
}
export function askToConnect(app: string): string {
  return `Ask an owner or admin to connect ${app}`
}
export const NOT_AVAILABLE_HERE = 'This install does not show figures from connected apps.'
export const BACKGROUND_PAUSED = 'Background work is paused for this workspace.'
export const NOT_YOURS = 'You cannot see this figure. Ask an owner or admin.'
export const ASK_AN_ADMIN = 'Ask an owner or admin.'

// ===== How a tile is made (Part 6) =====
export const SHEET_SOURCE = 'Source'
export const SHEET_ASKS_FOR = 'Asks for'
export const SHEET_SHOWS = 'Shows'
export const SHEET_REFRESHES = 'Refreshes'
export const SHEET_WHO = 'Who can see it'
export const SHEET_MADE_BY = 'Made by'
export const SHEET_EVERYONE_WHO_CAN_SEE = 'Everyone who can see this dashboard.'
export const READ_AS_YOU_OPEN = 'Read as you open the page, with your own access.'
export function lastRefreshedIn(when: string, seconds: string): string {
  return `Last refreshed ${when}, in ${seconds} seconds.`
}
export function noModelReads(source: string): string {
  return `This figure comes straight from ${source}. No AI model reads it.`
}
export function madeBy(who: string, when: string, describedAs: string | null): string {
  return describedAs === null ? `${who} on ${when}.` : `${who} on ${when}, from "${describedAs}"`
}
export function changedBy(who: string, when: string): string {
  return `Changed by ${who} on ${when}.`
}
export const SOMEONE = 'Someone'

// ===== Changing by hand (Part 5) =====
export const EDITOR_TITLE = 'Change this dashboard'
export const EDITOR_HINT = 'You are changing how this dashboard is laid out. Nothing is saved until you save this version.'
export const ADD_TO_DASHBOARD = 'Add to this dashboard'
export function addRow(tiles: number): string {
  return `A row of ${['', 'one', 'two', 'three', 'four'][tiles] ?? tiles}`
}
export const LABEL_FIELD = 'Label'
export const CHART_KIND_FIELD = 'Kind of chart'
export const TABLE_LIMIT_FIELD = 'Rows shown'
export const GOOD_FIELD = 'Which direction is good'
export const EVERY_FIELD = 'How often it refreshes'
export const NEW_TILE_LABEL = 'New tile'
export const CHART_KIND_WORDS: Readonly<Record<ChartKind, string>> = {
  bar: 'Bars',
  line: 'Lines',
  area: 'Area',
  parts: 'Parts of a whole',
}
export const GOOD_WORDS: Readonly<Record<GoodDirection, string>> = {
  up: 'Up',
  down: 'Down',
  none: 'Neither',
}
export const PART_WORDS: Readonly<Record<DashboardComponentName, string>> = {
  Stack: 'The dashboard',
  Columns: 'A row',
  Heading: 'A heading',
  Text: 'A paragraph of text',
  Section: 'A section',
  Stat: 'A figure',
  Chart: 'A chart',
  Table: 'A table',
  List: 'A list',
  Progress: 'A figure against its target',
}
export const SHOWN_NOW_OUTCOME = 'Saved. Everyone who can see this dashboard sees this version now.'

// ===== What an edit refuses (./edit.ts) =====
export const NOT_ON_DASHBOARD = 'That part is not on this dashboard.'
export const CANNOT_MOVE_ROOT = 'The dashboard itself cannot be moved.'
export const CANNOT_REMOVE_ROOT = 'The dashboard itself cannot be removed.'
export const ALREADY_FIRST = 'That part is already first.'
export const ALREADY_LAST = 'That part is already last.'
export const TOO_MANY_PARTS = 'A dashboard can hold at most 40 parts.'
export const NO_ROOM_AT_TOP = 'There is no room for another part at the top of this dashboard: it holds at most 20.'
export const ROW_NEEDS_TWO = 'A row holds two to four tiles, so this one stays. Remove the row instead.'
export const ROW_SIZE = 'A row holds two, three or four tiles.'
export const NOT_A_TILE = 'Only a figure, a chart, a table or a list has this setting.'
export const NOT_A_CHART = 'Only a chart has a kind.'
export const NOT_A_TABLE = 'Only a table has a number of rows to show.'
export const NOT_A_FIGURE = 'Only a figure has a direction that is good.'
export const LABEL_LENGTH = 'A label has 1 to 60 characters.'
export const TABLE_LIMIT_RANGE = 'A table shows 1 to 50 rows.'
export const NOT_A_SOURCE = 'That tile has no source of its own.'
export const EVERY_ONLY_APPS = 'Only a source from a connected app refreshes on a timer.'
export const EVERY_RANGE = 'A source refreshes between every 5 minutes and once a day.'
export const LAST_PART = 'A dashboard keeps at least one part.'
export const NOT_WORDS = 'Only a heading or a paragraph has words to change.'
export const HEADING_LENGTH = 'A heading has 1 to 120 characters.'
export const TEXT_LENGTH = 'A paragraph has 1 to 2,000 characters.'
export const NOT_A_LIST = 'Only a list has a number of items to show.'
export const LIST_LIMIT_RANGE = 'A list shows 1 to 50 items.'
export const NOT_A_PROGRESS = 'Only a figure against its target has a target.'
export const TARGET_NOT_A_NUMBER = 'A target is a number, such as 1500.'
export const NOT_A_SECTION = 'Only a section has a title and parts of its own.'
export const SECTION_TITLE_LENGTH = "A section's title has 1 to 60 characters, and at least one of them is a letter, a figure or a mark."
export const SECTION_FULL = 'A section holds at most 20 parts.'
export const SECTION_KEEPS_ONE = 'A section keeps at least one part, so this one stays. Remove the section instead.'
export const ROW_IS_FULL = 'A row holds at most four tiles.'
// Editing in place (./width-edit.ts, D23)
export const NO_WIDTH = 'The dashboard itself is always as wide as the page.'
export const NOT_A_WIDTH = 'A part is a quarter, a third, a half, two-thirds or the full width of the dashboard.'
export const NOT_A_PLACE = 'A part goes on the dashboard itself or in a section.'
export const NOT_INTO_A_ROW = 'A part goes on the dashboard itself or in a section, never into a row.'
export const SECTION_IN_SECTION = 'A section never goes inside another section.'
export const NOT_A_POSITION = 'A part goes at a place counted from 0.'
export const ROWS_KEPT = 'A row stays as it is where its tiles would put more than 20 parts in one place.'

// ===== History (Part 7) =====
export const VERSION_STATUS_WORDS: Readonly<Record<VersionStatus, string>> = {
  shown: 'Shown now',
  replaced: 'Shown before',
  waiting: 'Waiting for approval',
  refused: 'Refused',
  withdrawn: 'Withdrawn',
}
export const SHOW_VERSION_AGAIN = 'Show this version again'
export const SAVED_AS_NEW_VERSION = 'It is saved as a new version.'
export function showVersionAgainTitle(when: string): string {
  return `Show the version of ${when} again?`
}
export const SHOW_TWO_VERSIONS = 'Show the two versions'
export const HIDE_TWO_VERSIONS = 'Hide the two versions'
export const WAITING_FOR_YOU = 'A change to this dashboard is waiting for your approval.'
export const NEEDS_APPROVAL_NOTICE =
  'Another manager must approve this version before other people see it. Until then everyone sees the dashboard as it is now.'
export const FEEDS_CHANGED = 'Where the figures come from'

// ===== Answers the browser could not read (./parse.ts) =====
export const UNREADABLE_LIST = 'The dashboards could not be read. Try again.'
export const UNREADABLE_DASHBOARD = 'This dashboard could not be read. Try again.'
export const UNREADABLE_FIGURES = 'The latest figures could not be read. Try again.'
export const UNREADABLE_HISTORY = "This dashboard's history could not be read. Try again."
export const UNREADABLE_VERSION = 'This version could not be read. Try again.'
export const UNREADABLE_COMPARISON = 'This comparison could not be read. Try again.'
export const UNREADABLE_REFRESH = 'The answer to the refresh could not be read. Look at the dashboard again.'
export const UNREADABLE_DELETED = 'The answer to deleting the dashboard could not be read. Look at the list again.'
export const UNREADABLE_STARTERS = 'The starting points could not be read. Try again.'
export const UNREADABLE_DRAFT = 'The draft could not be read. Try again.'
export const UNREADABLE_CATALOGUE = 'The list of parts a dashboard can hold could not be read. Try again.'
export const UNREADABLE_SOURCES = 'What a dashboard can read could not be read. Try again.'
export const UNREADABLE_TRIAL = 'The answer to the trial could not be read. Try again.'

// ===== Drawing a page (components/a2ui/page-surface.tsx) =====
export const SURFACE_REFUSED = 'This dashboard cannot be shown: this version of Automatos cannot draw how it is laid out.'
export const FIGURES_REFUSED = 'This dashboard cannot be shown: its latest figures could not be read. Try again.'

// ===== A list, a target and a section, drawn (components/dashboards/tiles/) =====
export const NO_FIGURE_YET = 'There is no figure yet, so no share of the target is shown.'
export const NO_TARGET = 'There is no target to measure against, so no share is shown.'
export const TARGET_NOT_ABOVE_ZERO = 'The target is zero or less, so no share of it can be shown.'
export const FIGURE_NOT_A_NUMBER = 'The figure is not a number, so no share of the target is shown.'
export const TARGET_SENT_NOT_A_NUMBER = 'The target is not a number, so no share is shown.'
export const SHARE_TOO_LARGE = 'The figure is too large against the target for its share to be shown.'
export const TARGET_ON_TILE = 'the target is set on the tile by a manager'
/** Beside a figure: "of 1,500 kg", or "of 1,500" with no unit. */
export function ofTarget(target: string, unit: string | null): string {
  return unit === null ? `of ${target}` : `of ${target} ${unit}`
}
/** The bar's name for a screen reader: "82 per cent". */
export function perCent(share: number): string {
  return `${share} per cent`
}
/** Under the bar: "82%", and "82% · the target is set on the tile by a manager" when it is. */
export function shareLine(share: number, setOnTile: boolean): string {
  return setOnTile ? `${share}%${SOURCE_SEPARATOR}${TARGET_ON_TILE}` : `${share}%`
}

// ===== Times (./format.ts) =====
export const JUST_NOW = 'just now'
export function minutesAgo(minutes: number): string {
  return `${minutes} min ago`
}
export function hoursAgo(hours: number): string {
  return hours === 1 ? '1 hour ago' : `${hours} hours ago`
}
export function daysAgo(days: number): string {
  return days === 1 ? '1 day ago' : `${days} days ago`
}
export function todayAt(time: string): string {
  return `today at ${time}`
}
export function yesterdayAt(time: string): string {
  return `yesterday at ${time}`
}
export function onDayAt(day: string, time: string): string {
  return `on ${day} at ${time}`
}
/** A table's `datetime`: "7 Dec, 09:00". */
export function dayAndTime(day: string, time: string): string {
  return `${day}, ${time}`
}
export const HOURLY = 'hourly'
export const DAILY = 'daily'
export function everyMinutes(minutes: number): string {
  return minutes === 1 ? 'every minute' : `every ${minutes} minutes`
}
export function everyHours(hours: number): string {
  return `every ${hours} hours`
}
export function everyDays(days: number): string {
  return `every ${days} days`
}
export function everySeconds(seconds: number): string {
  return `every ${seconds} seconds`
}

// ===== A tile, drawn (components/dashboards/tiles/) =====
export { NO_VALUE } from '@/lib/described-pages/labels'
export const AUTO = 'Auto'
export const NO_FIGURE = 'No figure'
export const CHANGE_UP = 'up'
export const CHANGE_DOWN = 'down'
export const BETTER = 'better'
export const WORSE = 'worse'
export const BEING_DRAFTED = 'Being drafted'
export const CHANGED_NOT_SAVED = 'Changed, not saved'
export const SELECTED = 'Selected'
export const NOT_CONNECTED_WORDS = 'not connected'
export const NOT_REFRESHING = 'not refreshing'
/** "Menu for Orders this week": the name of a tile's menu button. */
export function tileMenu(label: string): string {
  return `Menu for ${label}`
}
/** A source line's time: "refreshes hourly". */
export function refreshesLower(every: string): string {
  return `refreshes ${every}`
}
/** A source line's time: "last refreshed 3 days ago". */
export function lastRefreshedLower(when: string): string {
  return `last refreshed ${when}`
}
/** A source line's time: "last tried today at 14:02". */
export function lastTriedLower(when: string): string {
  return `last tried ${when}`
}
/** A state's line followed by what anyone who is not a manager is told to do. */
export function withAsk(line: string, ask: string): string {
  return `${line} ${ask}.`
}
/** "Showing 5 of 23", or "Showing 5" when the source gave no total. */
export function showing(count: number, total: number | null): string {
  return total === null ? `Showing ${count}` : `Showing ${count} of ${total}`
}
/** What a chart is, for a screen reader, by its kind. */
export const CHART_KIND_ALT: Readonly<Record<ChartKind, string>> = {
  bar: 'bar chart',
  line: 'line chart',
  area: 'area chart',
  parts: 'parts of a whole',
}
/** A chart's text alternative: "Orders by day, 27 Nov to 10 Dec: bar chart", or without the span. */
export function chartAlt(label: string, kind: string, span: readonly [string, string] | null): string {
  return span === null ? `${label}: ${kind}` : `${label}, ${span[0]} to ${span[1]}: ${kind}`
}
/** One part of a whole for a screen reader: "Coffee 42%". */
export function partAlt(label: string, share: string): string {
  return `${label} ${share}`
}

// ===== How a tile is made, drawn (components/dashboards/tiles/how-made-sheet.tsx) =====
export const SHEET_TILE = 'Tile'
export const EACH_OWN_ACCESS = 'Each person sees what their own access allows.'
export const HOW_MADE_NOTE =
  'Every figure on a dashboard has one of these. It is read from the stored dashboard, not written by Auto when you open it.'
/** "Hourly." or "Every 5 minutes.": how often a source from a connected app refreshes. */
export function refreshesSentence(every: string): string {
  return `${every.charAt(0).toUpperCase()}${every.slice(1)}.`
}
/** "Last refreshed today at 14:02." when the run's length is not known. */
export function lastRefreshedAt(when: string): string {
  return `Last refreshed ${when}.`
}
export function readByModuleRules(module: string): string {
  return `Read as you open the page, by the ${module} module's own record rules.`
}
export function asModuleAllows(module: string): string {
  return `Each person sees only the records the ${module} module lets them see.`
}
/** What a figure from a module's records comes from, for the line that no AI model reads it. */
export function moduleRecords(module: string): string {
  return `the ${module} module's records`
}

// ===== The components page (app/dashboards/components) =====
export const COMPONENTS_EYEBROW = 'Dashboards'
export const COMPONENTS_TITLE = 'Dashboard'
export const COMPONENTS_TITLE_ACCENT = 'components'
export const COMPONENTS_LEDE =
  'Every dashboard is built from these ten components and nothing else. Style this page once, through the tokens your theme sets, and every dashboard follows. Each part below names the tokens it paints from.'
export const COMPONENTS_STATES_TITLE = 'The twelve states'
export const COMPONENTS_STATES_LEDE =
  'On a Stat tile and a Chart tile, then on a List and a Progress. States 1 to 9 come from the server; 10 to 12 belong to the page. Every state has its words: swap every colour and each still reads.'
export const COMPONENTS_FOCUS_NOTE = 'Tab to a tile to see its keyboard focus: the ring outline, drawn on top of any other edge.'
export const COMPONENTS_STACK_NOTE = "Every dashboard's root is a Stack. It draws nothing of its own."
export const COMPONENTS_LOADING = 'Loading the components'
export const COMPONENTS_WORKSPACE_FAILED = 'Your workspace could not be loaded.'
export const COMPONENTS_FAILED_TITLE = 'The components failed to load'
export const COMPONENT_NOTES: Readonly<Record<DashboardComponentName, string>> = {
  List: 'title 13.5/500 · second line: muted-foreground · status: a chip in words, in the ink of its tone (success, warn-ink, destructive) when the list colours its word, else plain · time: mono 11 at the end · footer: Showing n of total',
  Progress: 'figure: mono 32/500, the target beside it in muted-foreground · bar: primary on secondary, the share in words and figures',
  Section: 'a rule on top · its title as a heading · its parts under it, gap 16 · never inside another Section',
  Stat: 'value: mono 32/500 · change: success or destructive only when good is set',
  Chart: 'series: chart-1 to chart-5, in order · axes and grid: border · labels: mono 10.5, muted-foreground',
  Table: 'header: mono 10.5 capitals · rules: border · figures right-aligned in mono · footer: Showing n of total',
  Heading: 'heading role 20/500 · no frame, no source',
  Text: 'text role 14/1.55, at most 72 characters a line · no frame, no source',
  Columns: 'gap 16 · equal widths · four fall to two below 848 px, everything to one below 416 px · three fall to one below 632 px',
  Stack: 'the page itself: rows top to bottom, gap 16',
}
export const COMPONENT_TOKENS: Readonly<Record<DashboardComponentName, readonly string[]>> = {
  List: ['border', 'foreground', 'muted-foreground', 'success', 'warn-ink', 'destructive'],
  Progress: ['primary', 'secondary', 'muted-foreground'],
  Section: ['border', 'foreground'],
  Stat: ['card', 'border', 'radius', 'success', 'destructive'],
  Chart: ['chart-1', 'chart-2', 'chart-3', 'chart-4', 'chart-5', 'border', 'muted-foreground'],
  Table: ['border', 'muted-foreground'],
  Heading: ['foreground'],
  Text: ['foreground'],
  Columns: [],
  Stack: [],
}
export const STATE_TITLES: readonly string[] = [
  '1 Working',
  '2 Waiting for its first figures',
  '3 Nothing to show',
  '4 Part of the answer',
  '5 Out of date',
  '6 Failed',
  '7 App not connected',
  '8 Not available here',
  '9 Not yours to see',
  '10 Refreshing',
  '11 Being drafted',
  '12 Changed, not saved · selected',
]
export const FOR_A_MANAGER = 'As a manager sees it'
export const FOR_A_MEMBER = 'As anyone else sees it'
export const ON_A_LIST_AND_A_PROGRESS = 'On a List and a Progress, as a manager sees them'
export function columnsOf(count: number): string {
  return `Columns of ${['', 'one', 'two', 'three', 'four'][count] ?? count}`
}

// ===== The Dashboards page and a dashboard, open, drawn (components/dashboards/page/, open/) =====
/** The line under the title for a manager: "Your numbers, from the apps Acme has connected." */
export function managerLede(workspace: string): string {
  return `Your numbers, from the apps ${workspace} has connected.`
}
/** The line under the title for anyone else: "Dashboards shared with everyone in Acme." */
export function memberLede(workspace: string): string {
  return `Dashboards shared with everyone in ${workspace}.`
}
/** The heading over a manager's cards: "Acme's dashboards". */
export function workspaceDashboards(workspace: string): string {
  return `${workspace}'s dashboards`
}
export const NOTHING_SHARED_LINE = 'An owner or admin makes them.'
export const NEVER_APPROVED_LINE = 'Listed to managers only until another manager approves it. Nobody else can open it.'
/** Who will see a dashboard never shown yet: "Everyone in Acme, once approved". */
export function onceApproved(who: string): string {
  return `${who}, once approved`
}
/** "Changed today at 14:02", "Changed 9 Dec". */
export function changedWhen(when: string): string {
  return `Changed ${when}`
}
/** "Saved by Ana today at 16:20", or "Saved today at 16:20" with no name. */
export function savedByWhen(who: string | null, when: string): string {
  return who === null ? `Saved ${when}` : `Saved by ${who} ${when}`
}
export const COMPONENTS_LINK = 'Dashboard components'
export const LIST_FAILED_TITLE = 'The dashboards failed to load'
export const DASHBOARD_FAILED_TITLE = 'This dashboard failed to load'
export const DESCRIBED_AS = 'Described as'
export const LIVE_LINE = 'Live: read as the page opens'
export const NOT_REFRESHED_YET = 'Not refreshed yet'
export const MORE_FOR_DASHBOARD = 'More for this dashboard'
export const DELETE_THIS_DASHBOARD = 'Delete this dashboard'
export const AUDIENCE_DESCRIPTION = 'Only owners and admins can change it, whichever you choose.'
/** What "Managers only" means: "Owners and admins of Acme. Nobody else sees that it exists." */
export function managersOnlyMeans(workspace: string): string {
  return `Owners and admins of ${workspace}. Nobody else sees that it exists.`
}
export const EVERYONE_MEANS =
  'Every member can open it and read its figures. Tiles about spend still show only to those allowed to see spend.'
export const SAVE_WHO_CAN_SEE = 'Save who can see it'
export const SAVED_MANAGERS_ONLY = 'Saved. Only owners and admins can see it now.'
/** Who can see it, once saved: "Saved. Everyone in Acme can see it now." */
export function savedEveryone(workspace: string): string {
  return `Saved. Everyone in ${workspace} can see it now.`
}
/** "Orders this week was deleted." */
export function dashboardDeleted(title: string): string {
  return `${title} was deleted.`
}
/** Who made a dashboard a person made, in its bar: "Made by Ana". A dashboard Auto made says "Made by Auto". */
export function madeByPerson(name: string): string {
  return `Made by ${name}`
}
export const NOTHING_SHOWN_YET = 'Nothing is shown on this dashboard yet.'
export const NOTHING_SHOWN_LINE =
  'Its first version is waiting for another manager to approve it. Until then only owners and admins see it listed, and nobody else can open it.'

// ===== Describing a dashboard, drawn (components/dashboards/draft/) =====
export const BUILD = 'Build'
export const SEND = 'Send'
export const STOP = 'Stop'
/** The example under "What do you want to see?". */
export const DESCRIBE_EXAMPLE = 'Orders and refunds this week, and what sold best.'
export const CHANGE_EXAMPLE = 'Say what to add, remove or show differently'
export const CONNECTED_PREFIX = 'Connected: '
export const AUTO_SEES_ANSWERS = 'Auto sees what each app can answer, never your figures.'
/** The line under the box: "Connected: Shop, Mail · Auto sees what each app can answer, never your figures." */
export function connectedLine(apps: readonly string[]): string {
  return `${CONNECTED_PREFIX}${apps.join(', ')}${SOURCE_SEPARATOR}${AUTO_SEES_ANSWERS}`
}
export const NOTHING_CONNECTED_LINE =
  'Nothing is connected yet. Auto can build from what Automatos itself knows: the agents, the board and what waits for you.'
export const DRAFT = 'Draft'
export const YOU_SEE_FIGURES = 'You see the figures. Auto does not.'
export const NO_DRAFT_MADE = 'No draft was made, so there is nothing to save or discard.'
export const NOTHING_ADDED = 'Nothing was added.'
export const STARTERS_LINE = 'One press makes a draft. Nothing is saved until you save it.'
export const START_FROM_THIS = 'Start from this'
export const STARTERS_FAILED_TITLE = 'The starting points failed to load'
/** Where a starting point reads from: "From Shop, Mail", or "From Automatos" when it needs no app. */
export function fromApps(apps: readonly string[]): string {
  return `From ${apps.length === 0 ? AUTOMATOS_SOURCE : apps.join(', ')}`
}
/** "Zendesk is not connected". */
export function appNotConnected(app: string): string {
  return `${app} is not connected`
}
export const CHANGE_A_TILE = 'Change a tile'
export const CHANGING_A_TILE = 'Changing a tile'
export const TILE_CHANGE_NOTE = 'Auto changes how this tile asks and draws. It never sees the figures.'
/** What each quick choice in the panel says to Auto about the tile. */
export const QUICK_SENTENCES: Readonly<Record<'weekly' | 'monthly' | 'table', { readonly label: string; readonly sentence: string }>> = {
  weekly: { label: QUICK_WEEKLY, sentence: 'Show it by week.' },
  monthly: { label: QUICK_MONTHLY, sentence: 'Show it by month.' },
  table: { label: QUICK_AS_TABLE, sentence: 'Show it as a table.' },
}
/** A tile's line in the panel: "Chart · Shop · List orders". */
export function tileLine(parts: readonly string[]): string {
  return parts.join(SOURCE_SEPARATOR)
}
export const HELD_ELSEWHERE = 'A draft you have not saved is waiting.'
export const OPEN_THE_DRAFT = 'Open the draft'
export const DRAFT_CARD_LABEL = 'Dashboard draft'

// ===== Changing by hand, drawn (components/dashboards/edit/) =====
export const WORDS_FIELD = 'Words'
export const WHAT_IT_SHOWS = 'What it shows:'
export const SAY_IT_TO_AUTO_LINE = 'To change what a tile shows or where it comes from, say it to Auto.'
export const SAY_IT_TO_AUTO = 'Say it to Auto'
/** Under "How often it refreshes": how many tiles share the source, since changing it changes it for all of them. */
export function sharedBy(tiles: number, what: string): string {
  return tiles <= 1 ? `Only this tile uses ${what}.` : `Shared by ${tiles} tiles that use ${what}. Changing it changes it for all of them.`
}
/** A choice of how often a source refreshes: "Hourly", "Every 5 minutes". */
export function everyChoice(every: string): string {
  return `${every.charAt(0).toUpperCase()}${every.slice(1)}`
}
/** A choice of how many rows a table shows. */
export function rowsChoice(rows: number): string {
  return rows === 1 ? '1 row' : `${rows} rows`
}
export const LIST_LIMIT_FIELD = 'Items shown'
/** A choice of how many items a list shows. */
export function itemsChoice(items: number): string {
  return items === 1 ? '1 item' : `${items} items`
}
export const TARGET_FIELD = 'Target'
// ===== A list's status colours (D22) =====
export const TONES_FIELD = 'Status colours'
export const NO_TONES = 'No status has a colour: each is drawn the same.'
export const TONE_WORDS: Readonly<Record<StatusTone, string>> = { good: 'Good', warn: 'Needs attention', bad: 'Bad' }
export const NEW_STATUS_WORD = 'New status word'
export const NEW_STATUS_TONE = 'Its colour'
export const ADD_TONE = 'Add a status colour'
export function statusWordField(row: number): string {
  return `Status word ${row}`
}
export function statusToneField(row: number): string {
  return `Colour of status word ${row}`
}
export function removeTone(word: string): string {
  return `Remove the colour of “${word}”`
}
export const NOT_A_LIST_TONES = 'Only a list has status colours.'
export const NO_SUCH_TONE = 'That status colour is not on this list.'
export const STATUS_WORD_LENGTH = 'A status word has 1 to 60 characters, and at least one of them is a letter, a figure or a mark.'
export const TONES_FULL = 'A list colours at most 12 status words.'
/** A word already listed, in any case or with spaces around it. */
export function statusWordListed(word: string): string {
  return `“${word}” already has a colour: each status word has one.`
}
/** "How this is made": which status words are marked and as what, and that the marks are part of the dashboard. */
export const SHEET_TONES = 'Status colours'
const TONE_MARKS: Readonly<Record<StatusTone, string>> = { good: 'marked good', warn: 'marked as needing attention', bad: 'marked bad' }
export function tonesLine(entries: readonly { readonly status: string; readonly tone: StatusTone }[]): string {
  const marks = entries.map((entry) => `${entry.status.trim()} is ${TONE_MARKS[entry.tone]}`).join('; ')
  return `${marks}. The marks are part of the dashboard, saved and approved with it.`
}
export const TARGET_FROM_SOURCE = 'The target comes from a source. A number typed here replaces it.'
export const TITLE_FIELD = 'Title'
export const ADD_SECTION = 'A section'
export const NEW_SECTION_TITLE = 'New section'
export const ADD_TO_SECTION = 'Add to this section'
export const REMOVE_SECTION = 'Remove the section'
export const KEEP_SECTION = 'Keep it'
/** The question before a section is removed: "Remove the section “Orders”?". */
export function removeSectionTitle(title: string): string {
  return `Remove the section “${title}”?`
}
/** How many tiles go with a section that is removed. */
export function sectionGoesWith(tiles: number): string {
  if (tiles === 0) return 'Everything in it is removed with it. Nothing is saved until you save this version.'
  const which = tiles === 1 ? 'The 1 tile in it goes' : `The ${tiles} tiles in it go`
  return `${which} with it, and so does everything else in it. Nothing is saved until you save this version.`
}
export const DROP_CHANGE_TITLE = 'Drop this change?'
export const DROP_CHANGE_LINE = 'Nothing you changed here is saved. The dashboard stays as it is.'
export const KEEP_CHANGING = 'Keep changing'
export const DROP_CHANGE = 'Drop the change'

// ===== History, compare and approval, drawn (components/dashboards/history/) =====
/** Under "History": "Orders this week · newest first". */
export function historyLede(title: string): string {
  return `${title}${SOURCE_SEPARATOR}newest first`
}
/** A version's number in the history: "Version 4". */
export function versionNumber(number: number): string {
  return `Version ${number}`
}
export const YOU = 'You'
export const LOADING_HISTORY = 'Loading the history'
export const NO_VERSIONS = 'This dashboard has no versions yet.'
/** The waiting version's line for the manager who may approve it: "Note: By week · saved by Ana, today at 15:10". */
export function waitingFacts(note: string | null, who: string | null, when: string): string {
  const saved = who === null ? `saved ${when}` : `saved by ${who}, ${when}`
  return note === null ? `${saved.charAt(0).toUpperCase()}${saved.slice(1)}` : `Note: ${note}${SOURCE_SEPARATOR}${saved}`
}
export const APPROVED_OUTCOME = 'Approved. Everyone who can see this dashboard sees this version now.'
export const REFUSED_OUTCOME = 'Refused. The dashboard stays as it was.'
/** One side of a comparison: "Version 4, waiting for approval". */
export function sideWords(number: number | null, status: string): string {
  return number === null ? status : `Version ${number}, ${status.toLowerCase()}`
}
export const NOTHING_SHOWN_SIDE = 'Nothing shown'
/** Under "What changed": "Version 4, waiting for approval, against version 3, shown now." */
export function compareLede(right: string, left: string): string {
  return `${right}, against ${left.charAt(0).toLowerCase()}${left.slice(1)}.`
}
export const GROUP_SOURCES = 'Sources'
export const GROUP_CHANGED = 'Changed'
export const GROUP_ADDED = 'Added'
export const GROUP_REMOVED = 'Removed'
export const NOTHING_IN_GROUP = 'Nothing.'
/** How a part is named in a comparison: "“Orders this week”, a figure". */
export function partNamed(name: string, kind: string): string {
  return `“${name}”, ${kind.charAt(0).toLowerCase()}${kind.slice(1)}`
}
/** A part that changed: "“Orders this week”, a figure: its label and which direction is good changed." */
export function partChanged(named: string, what: string): string {
  return `${named}: its ${what} changed.`
}
/** A part added or removed: "“Payouts”, a figure." */
export function partListed(named: string): string {
  return `${named}.`
}
/** A source that changed: "Where “Orders this week” gets its figures changed." */
export function sourceChangedFor(tiles: string): string {
  return `Where ${tiles} gets its figures changed.`
}
export const SOURCES_CHANGED = 'Where the figures come from changed.'
/** A source whose refresh time alone changed: "How often “Orders this week” refreshes changed." */
export function refreshChangedFor(tiles: string): string {
  return `How often ${tiles} refreshes changed.`
}
/** The words for a part's settings in a comparison; any other is "how it shows its figures". */
export const SETTING_WORDS: Readonly<Record<string, string>> = {
  label: 'label',
  text: 'words',
  kind: 'kind of chart',
  good: 'direction that is good',
  limit: 'number of rows shown',
  children: 'order of its parts',
  title: 'title',
  of: 'target',
  unit: 'unit',
  tones: 'status colours',
  width: 'width',
  place: 'place on the dashboard',
}
export const OTHER_SETTINGS = 'how it shows its figures'
export const NOTHING_BEFORE = 'Nothing was shown before.'
export const LOADING_VERSION = 'Loading the version'
/** The confirmation's line where a version waits for approval like any other. */
export const RESTORE_WAITS = 'Where approval is on, it waits for another manager like any other change.'

// Editing in place (PRD-300, 11 Dec)
export const EDITING_HINT = 'Drag a part by its handle to move it, or use More. Pick its width on it, and click a title to change it.'
/** The words of the width chips on a part. */
export const WIDTH_WORDS = { quarter: 'Quarter', third: 'Third', half: 'Half', 'two-thirds': '2/3', full: 'Full' } as const
export const CHANGE_TITLE_HINT = 'Click to change it'
export const ITS_PLACE = 'Its place'
/** The handle that drags a part: "Drag “Orders” to move it". */
export function partHandle(name: string): string {
  return `Drag “${name}” to move it`
}
/** The width chips of a part. */
export function partWidths(name: string): string {
  return `Width of “${name}”`
}
/** The chart's kind chips. */
export function partKinds(name: string): string {
  return `Kind of chart of “${name}”`
}
/** The button that opens a part's less common fields. */
export function partMore(name: string): string {
  return `More for “${name}”`
}
/** The button that removes a part. */
export function partRemove(name: string): string {
  return `Remove “${name}”`
}
/** The button that asks Auto about a part. */
export function partAskAuto(name: string): string {
  return `Ask Auto about “${name}”`
}

// Tell Auto bar (PRD-300, 11 Dec)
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
