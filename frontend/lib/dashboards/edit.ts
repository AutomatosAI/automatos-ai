/**
 * PRD-300 §5.3 and §5.5 (US-209, US-215) — the edits a manager makes by hand, as pure functions of a page message.
 * Each returns a NEW message and never touches the one given. Each keeps the message one the server accepts: one
 * root, every part the child of exactly one container, a row holds two to four parts, a stack at most twenty, a
 * page at most forty parts, the caps of the catalogue. Where an edit cannot, it answers the message it was given and
 * the sentence that says why. A tile's source is not changed here: that is said to Auto.
 *
 * New parts go at the end of the dashboard. A new row holds new paragraphs: a tile needs a source, and only Auto
 * gives one. Removing the last part that reads a feed drops the feed's definition, so it no longer runs.
 */
import {
  CHART_KINDS,
  COLUMNS_CHILDREN,
  COMPONENTS_MAX,
  EVERY,
  FEEDS_EXTENSION,
  GOOD_DIRECTIONS,
  HEADING_TEXT_MAX,
  LABEL_MAX,
  ROOT_ID,
  STACK_CHILDREN,
  TABLE_LIMIT,
  TEXT_MAX,
  type ChartKind,
  type GoodDirection,
} from '@/lib/a2ui/limits'
import { isRecord } from '@/lib/described-pages/guards'
import {
  childrenOf,
  componentOf,
  feedsOf,
  isTile,
  parentOf,
  partsUnder,
  rootOf,
  sourceKindOf,
  usesFeed,
  type FeedDefinition,
} from './document'
import {
  ALREADY_FIRST,
  ALREADY_LAST,
  CANNOT_MOVE_ROOT,
  CANNOT_REMOVE_ROOT,
  EVERY_ONLY_APPS,
  EVERY_RANGE,
  HEADING_LENGTH,
  LABEL_LENGTH,
  LAST_PART,
  NEW_HEADING_TEXT,
  NEW_TEXT_TEXT,
  NOT_A_CHART,
  NOT_A_FIGURE,
  NOT_A_SOURCE,
  NOT_A_TABLE,
  NOT_A_TILE,
  NOT_ON_DASHBOARD,
  NOT_WORDS,
  NO_ROOM_AT_TOP,
  ROW_NEEDS_TWO,
  ROW_SIZE,
  TABLE_LIMIT_RANGE,
  TEXT_LENGTH,
  TOO_MANY_PARTS,
} from './labels'
import type { PageComponent, PageMessage } from './types'

/** An edit's outcome: the new message, or the one given and the sentence that says why it stays. */
export interface Edited {
  readonly message: PageMessage
  readonly refused: string | null
}

/**
 * The sentences that name the page when moving or removing a part is refused. A dashboard's are the default; a
 * module's page, edited by the same moves (PRD-300 US-221), passes its own.
 */
export interface PartWords {
  readonly notOnPage: string
  readonly cannotMoveTop: string
  readonly cannotRemoveTop: string
  readonly rowKeepsTwo: string
  readonly topKeepsOne: string
}

export const DASHBOARD_PART_WORDS: PartWords = Object.freeze({
  notOnPage: NOT_ON_DASHBOARD,
  cannotMoveTop: CANNOT_MOVE_ROOT,
  cannotRemoveTop: CANNOT_REMOVE_ROOT,
  rowKeepsTwo: ROW_NEEDS_TWO,
  topKeepsOne: LAST_PART,
})

const TOOL_SOURCE = 'tool'
const HEADING_ID = 'heading'
const TEXT_ID = 'text'
const ROW_ID = 'row'

function done(message: PageMessage): Edited {
  return { message, refused: null }
}

function refuse(message: PageMessage, sentence: string): Edited {
  return { message, refused: sentence }
}

function withComponents(message: PageMessage, components: readonly PageComponent[]): PageMessage {
  return { ...message, createSurface: { ...message.createSurface, components } }
}

function replaced(message: PageMessage, next: PageComponent): PageMessage {
  const components = message.createSurface.components.map((component) => (component.id === next.id ? next : component))
  return withComponents(message, components)
}

function withChildren(component: PageComponent, children: readonly string[]): PageComponent {
  return { ...component, children }
}

function childRange(container: PageComponent): { readonly min: number; readonly max: number } {
  return container.component === 'Columns' ? COLUMNS_CHILDREN : STACK_CHILDREN
}

function textLength(text: string): number {
  return [...text].length
}

function moveBy(message: PageMessage, id: string, step: number, words: PartWords): Edited {
  if (id === ROOT_ID) return refuse(message, words.cannotMoveTop)
  const parent = parentOf(message, id)
  if (parent === undefined) return refuse(message, words.notOnPage)
  const children = childrenOf(parent)
  const at = children.indexOf(id)
  const to = at + step
  if (to < 0) return refuse(message, ALREADY_FIRST)
  if (to >= children.length) return refuse(message, ALREADY_LAST)
  const order = children.map((child, index) => (index === at ? children[to] : index === to ? id : child))
  return done(replaced(message, withChildren(parent, order)))
}

/** Moves a part one place up among its container's parts. */
export function moveUp(message: PageMessage, id: string, words: PartWords = DASHBOARD_PART_WORDS): Edited {
  return moveBy(message, id, -1, words)
}

/** Moves a part one place down among its container's parts. */
export function moveDown(message: PageMessage, id: string, words: PartWords = DASHBOARD_PART_WORDS): Edited {
  return moveBy(message, id, 1, words)
}

function withFeeds(message: PageMessage, feeds: Readonly<Record<string, FeedDefinition>>): PageMessage {
  const metadata: Readonly<Record<string, unknown>> = message.createSurface.metadata ?? {}
  const extensions = isRecord(metadata.extensions) ? metadata.extensions : {}
  return {
    ...message,
    createSurface: {
      ...message.createSurface,
      metadata: { ...metadata, extensions: { ...extensions, [FEEDS_EXTENSION]: feeds } },
    },
  }
}

/** `message` without the feeds of `keys` that no part still reads. */
function withoutUnusedFeeds(message: PageMessage, keys: readonly string[]): PageMessage {
  const components = message.createSurface.components
  const unused = keys.filter((key) => !components.some((component) => usesFeed(component, key)))
  if (unused.length === 0) return message
  const feeds = Object.fromEntries(Object.entries(feedsOf(message)).filter(([key]) => !unused.includes(key)))
  return withFeeds(message, feeds)
}

/** Removes a part and every part under it; a row keeps two parts and the dashboard one. */
export function removePart(message: PageMessage, id: string, words: PartWords = DASHBOARD_PART_WORDS): Edited {
  if (id === ROOT_ID) return refuse(message, words.cannotRemoveTop)
  const parent = parentOf(message, id)
  if (parent === undefined) return refuse(message, words.notOnPage)
  const children = childrenOf(parent).filter((child) => child !== id)
  if (children.length < childRange(parent).min) {
    return refuse(message, parent.component === 'Columns' ? words.rowKeepsTwo : words.topKeepsOne)
  }
  const gone = new Set(partsUnder(message, id))
  const kept = message.createSurface.components
    .filter((component) => !gone.has(component.id))
    .map((component) => (component.id === parent.id ? withChildren(component, children) : component))
  const keys = Object.keys(feedsOf(message)).filter((key) =>
    message.createSurface.components.some((component) => gone.has(component.id) && usesFeed(component, key)),
  )
  return done(withoutUnusedFeeds(withComponents(message, kept), keys))
}

/** `count` ids of the server's form (`<base>_<n>`) that no part of the message has. */
function freeIds(message: PageMessage, base: string, count: number): readonly string[] {
  const taken = new Set(message.createSurface.components.map((component) => component.id))
  return Array.from({ length: COMPONENTS_MAX + count }, (_, index) => `${base}_${index + 1}`)
    .filter((id) => !taken.has(id))
    .slice(0, count)
}

/** Adds `parts` at the end of the dashboard: the first is the root's new child, the rest sit under it. */
function addAtEnd(message: PageMessage, parts: readonly PageComponent[]): Edited {
  const root = rootOf(message)
  if (root === undefined || parts.length === 0) return refuse(message, NOT_ON_DASHBOARD)
  if (message.createSurface.components.length + parts.length > COMPONENTS_MAX) return refuse(message, TOO_MANY_PARTS)
  const children = childrenOf(root)
  if (children.length >= childRange(root).max) return refuse(message, NO_ROOM_AT_TOP)
  const grown = withChildren(root, [...children, parts[0].id])
  const components = message.createSurface.components.map((component) => (component.id === root.id ? grown : component))
  return done(withComponents(message, [...components, ...parts]))
}

/** Adds a heading at the end of the dashboard. */
export function addHeading(message: PageMessage): Edited {
  const [id] = freeIds(message, HEADING_ID, 1)
  return addAtEnd(message, [{ id, component: 'Heading', text: NEW_HEADING_TEXT }])
}

/** Adds a paragraph of text at the end of the dashboard. */
export function addParagraph(message: PageMessage): Edited {
  const [id] = freeIds(message, TEXT_ID, 1)
  return addAtEnd(message, [{ id, component: 'Text', text: NEW_TEXT_TEXT }])
}

/** Adds a row of two, three or four new paragraphs at the end of the dashboard. */
export function addRow(message: PageMessage, size: number): Edited {
  if (!Number.isInteger(size) || size < COLUMNS_CHILDREN.min || size > COLUMNS_CHILDREN.max) {
    return refuse(message, ROW_SIZE)
  }
  const [rowId] = freeIds(message, ROW_ID, 1)
  const textIds = freeIds(message, TEXT_ID, size)
  const texts: PageComponent[] = textIds.map((id) => ({ id, component: 'Text', text: NEW_TEXT_TEXT }))
  return addAtEnd(message, [{ id: rowId, component: 'Columns', children: textIds }, ...texts])
}

/** Changes one part: `check` answers the sentence that refuses it, or null; `edit` answers the changed part. */
function changePart(
  message: PageMessage,
  id: string,
  check: (component: PageComponent) => string | null,
  edit: (component: PageComponent) => PageComponent,
): Edited {
  const component = componentOf(message, id)
  if (component === undefined) return refuse(message, NOT_ON_DASHBOARD)
  const refused = check(component)
  return refused === null ? done(replaced(message, edit(component))) : refuse(message, refused)
}

/** A tile's label: 1 to 60 characters. */
export function setLabel(message: PageMessage, id: string, label: string): Edited {
  return changePart(
    message,
    id,
    (component) => {
      if (!isTile(component)) return NOT_A_TILE
      return textLength(label) < 1 || textLength(label) > LABEL_MAX ? LABEL_LENGTH : null
    },
    (component) => ({ ...component, label }),
  )
}

/** A heading's or a paragraph's words: 1 to 120 characters for a heading, 1 to 2,000 for a paragraph. */
export function setText(message: PageMessage, id: string, text: string): Edited {
  return changePart(
    message,
    id,
    (component) => {
      if (component.component !== 'Heading' && component.component !== 'Text') return NOT_WORDS
      const heading = component.component === 'Heading'
      const max = heading ? HEADING_TEXT_MAX : TEXT_MAX
      if (textLength(text) >= 1 && textLength(text) <= max) return null
      return heading ? HEADING_LENGTH : TEXT_LENGTH
    },
    (component) => ({ ...component, text }),
  )
}

/** A chart's kind. */
export function setChartKind(message: PageMessage, id: string, kind: ChartKind): Edited {
  return changePart(
    message,
    id,
    (component) => (component.component === 'Chart' && CHART_KINDS.includes(kind) ? null : NOT_A_CHART),
    (component) => ({ ...component, kind }),
  )
}

/** How many rows a table shows: 1 to 50. */
export function setTableLimit(message: PageMessage, id: string, limit: number): Edited {
  return changePart(
    message,
    id,
    (component) => {
      if (component.component !== 'Table') return NOT_A_TABLE
      return Number.isInteger(limit) && limit >= TABLE_LIMIT.min && limit <= TABLE_LIMIT.max ? null : TABLE_LIMIT_RANGE
    },
    (component) => ({ ...component, limit }),
  )
}

/** Which direction of a figure's change is good. */
export function setGoodDirection(message: PageMessage, id: string, good: GoodDirection): Edited {
  return changePart(
    message,
    id,
    (component) => (component.component === 'Stat' && GOOD_DIRECTIONS.includes(good) ? null : NOT_A_FIGURE),
    (component) => ({ ...component, good }),
  )
}

/**
 * How often a feed from a connected app refreshes, in seconds (every 5 minutes to once a day). It changes it for every
 * tile that reads the feed (./document.ts' `tilesOfFeed` says how many).
 */
export function setFeedEvery(message: PageMessage, key: string, seconds: number): Edited {
  const feeds = feedsOf(message)
  const feed = feeds[key]
  if (feed === undefined) return refuse(message, NOT_A_SOURCE)
  if (sourceKindOf(feed) !== TOOL_SOURCE) return refuse(message, EVERY_ONLY_APPS)
  if (!Number.isInteger(seconds) || seconds < EVERY.min || seconds > EVERY.max) return refuse(message, EVERY_RANGE)
  return done(withFeeds(message, { ...feeds, [key]: { ...feed, every: seconds } }))
}
