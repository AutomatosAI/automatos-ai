/**
 * PRD-300 §5.8 (US-209) — what a tile's frame says, from its feed's state and who is looking: which of the nine
 * states of the design brief's Part 1 it is in, whether it still draws figures under its line, the line in words
 * (the server's own sentence where it gave one), when it last refreshed, and the one action a manager gets or the
 * words anyone else reads. States 4 to 8 come in two forms: a tile that has figures keeps them under the line; one
 * that never had any shows the line alone. Pure.
 */
import { relativeTime, timeAt, type WritingOptions } from './format'
import {
  NOTHING_TO_SHOW,
  NOT_AVAILABLE_HERE,
  NOT_YOURS,
  OPEN_TOOLS,
  REFRESH,
  WAITING_FIRST_FIGURES,
  FAILED_LINE,
  UNCHECKED_SOURCE,
  askToConnect,
  connectApp,
  connectToSee,
  lastRefreshed,
  lastTried,
  partialLine,
} from './labels'
import type { FeedData, FeedSource, FeedState, FeedStatus } from './types'

/** The nine states the server names, as a tile's frame draws them. */
export type TileStateKind =
  | 'working'
  | 'waiting'
  | 'nothing'
  | 'partial'
  | 'stale'
  | 'failed'
  | 'not_connected'
  | 'unavailable'
  | 'not_yours'

/** The one action a manager gets on a tile, with its words. */
export type TileAction =
  | { readonly kind: 'refresh'; readonly label: string }
  | { readonly kind: 'open_tools'; readonly label: string }
  | { readonly kind: 'connect'; readonly app: string; readonly label: string }

/** Who is looking, and when: `manager` is the dashboard's `can_change`. */
export interface TileViewer {
  readonly manager: boolean
  readonly now: Date
  readonly writing?: WritingOptions
}

export interface TileState {
  readonly kind: TileStateKind
  /** The tile draws its figures (quieter when `line` is set). */
  readonly showsFigures: boolean
  /** The state's line, or null while the tile is working. */
  readonly line: string | null
  /** "Last refreshed 3 days ago" under figures kept on screen, or null. */
  readonly since: string | null
  /** A manager's one action, or null. */
  readonly action: TileAction | null
  /** What anyone who is not a manager reads in place of the action, or null. */
  readonly askWords: string | null
}

type StateFacts = Pick<TileState, 'kind' | 'line' | 'action' | 'askWords'>

function hasItems(value: unknown): boolean {
  return Array.isArray(value) && value.length > 0
}

/** True when the feed's data holds something to draw: a value, a point, a series, or a row. */
export function hasFigures(data: FeedData | null): boolean {
  if (data === null) return false
  return (
    (data.value !== undefined && data.value !== null)
    || hasItems(data.points)
    || hasItems(data.series)
    || hasItems(data.rows)
  )
}

/** The connected app's name for a tool feed; null for Automatos and a module. */
export function appOf(source: FeedSource): string | null {
  return source.kind === 'tool' ? source.app : null
}

function failedLine(state: FeedState, viewer: TileViewer): string {
  const sentence = state.error ?? FAILED_LINE
  if (state.tried_at === null) return sentence
  return `${sentence} ${lastTried(timeAt(state.tried_at, viewer.now, viewer.writing))}`
}

function refreshedLine(state: FeedState, viewer: TileViewer): string | null {
  return state.fetched_at === null ? null : lastRefreshed(relativeTime(state.fetched_at, viewer.now, viewer.writing))
}

function connectFacts(state: FeedState, viewer: TileViewer): StateFacts {
  const app = appOf(state.source) ?? (state.source.kind === 'unchecked' ? UNCHECKED_SOURCE : state.source.name)
  return {
    kind: 'not_connected',
    line: state.error ?? connectToSee(app),
    action: viewer.manager ? { kind: 'connect', app, label: connectApp(app) } : null,
    askWords: viewer.manager ? null : askToConnect(app),
  }
}

function plainFacts(kind: TileStateKind, line: string | null, action: TileAction | null = null): StateFacts {
  return { kind, line, action, askWords: null }
}

function managerOnly(viewer: TileViewer, action: TileAction): TileAction | null {
  return viewer.manager ? action : null
}

const FACTS: Readonly<Record<FeedStatus, (state: FeedState, viewer: TileViewer) => StateFacts>> = {
  ok: (state) =>
    hasFigures(state.data) ? plainFacts('working', null) : plainFacts('nothing', state.error ?? NOTHING_TO_SHOW),
  pending: () => plainFacts('waiting', WAITING_FIRST_FIGURES),
  partial: (state) => plainFacts('partial', state.error ?? partialLine(appOf(state.source))),
  stale: (state, viewer) =>
    plainFacts('stale', refreshedLine(state, viewer) ?? state.error ?? FAILED_LINE,
      managerOnly(viewer, { kind: 'refresh', label: REFRESH })),
  failed: (state, viewer) =>
    plainFacts('failed', failedLine(state, viewer), managerOnly(viewer, { kind: 'open_tools', label: OPEN_TOOLS })),
  not_connected: connectFacts,
  unavailable: (state) => plainFacts('unavailable', state.error ?? NOT_AVAILABLE_HERE),
  not_yours: (state) => plainFacts('not_yours', state.error ?? NOT_YOURS),
}

/** States whose figures stay on screen, quieter, under the line, when the tile has some. */
const KEEPS_FIGURES: ReadonlySet<TileStateKind> = new Set<TileStateKind>([
  'working', 'partial', 'stale', 'failed', 'not_connected', 'unavailable',
])
/** States that say when the figures kept on screen were refreshed (the stale line says it already). */
const SAYS_SINCE: ReadonlySet<TileStateKind> = new Set<TileStateKind>(['failed', 'not_connected', 'unavailable'])

/** What a tile's frame says for `state`; a tile whose feed has no state yet is waiting for its first figures. */
export function tileStateOf(state: FeedState | undefined, viewer: TileViewer): TileState {
  if (state === undefined) {
    return { kind: 'waiting', showsFigures: false, line: WAITING_FIRST_FIGURES, since: null, action: null, askWords: null }
  }
  const facts = FACTS[state.status](state, viewer)
  const showsFigures = KEEPS_FIGURES.has(facts.kind) && hasFigures(state.data)
  const since = showsFigures && SAYS_SINCE.has(facts.kind) ? refreshedLine(state, viewer) : null
  return { ...facts, showsFigures, since }
}
