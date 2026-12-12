/**
 * PRD-300, the "Tell Auto" bar (A2, A6, A7) — the sentences said about one unsaved version, kept in the browser as a
 * list: each with what was held before it (so Undo can put it back), what Auto answered, and what became of it
 * (working, open, kept, undone, stopped, no change, failed). The latest one is the answer card; the others are
 * "Earlier", newest first. Pure: every function returns a new list.
 */
import { componentOf } from '@/lib/dashboards/document'
import type { TurnFailure } from '@/lib/dashboards/describe'
import type { HeldDraft } from '@/lib/dashboards/draft-store'
import {
  AUTO_UNREACHABLE,
  FATE_WORDS,
  PROVIDER_DECLINED,
  STOPPED_NOTHING_CHANGED,
  keptTiles,
} from '@/lib/dashboards/labels-tell-auto'
import type { PageMessage } from '@/lib/dashboards/types'
import { isString } from '@/lib/described-pages/guards'

import { noteOf } from './outcomes'
import type { TurnEnd } from './use-describe-turn'

export type Fate = 'working' | 'open' | 'kept' | 'undone' | 'stopped' | 'no_change' | 'failed'

export interface Exchange {
  readonly id: number
  readonly sentence: string
  /** The tiles attached when it was sent. */
  readonly tileIds: readonly string[]
  readonly fate: Fate
  /** What the card says first: Auto's words, or the screen's sentence for a stop or a failure. */
  readonly words: string | null
  /** The line under it, or null. */
  readonly after: string | null
  readonly failure: TurnFailure | null
  /** How many tiles the change touched. */
  readonly touched: number
  /** What was held before the sentence: Undo and Stop put it back. */
  readonly before: HeldDraft | null
  /** The document before the sentence, for the marks. */
  readonly beforeDocument: PageMessage | null
  readonly dismissed: boolean
}

/** The fates the answer card shows; a kept or undone sentence closes it. */
const CARD_FATES: ReadonlySet<Fate> = new Set<Fate>(['working', 'open', 'no_change', 'failed', 'stopped'])

export type ExchangeEnd = Pick<Exchange, 'fate' | 'words' | 'after' | 'failure'>

/** What a turn's end makes of its sentence. A draft is open until Keep or Undo. */
export function endOf(end: TurnEnd, hadDraft: boolean): ExchangeEnd {
  const { outcome } = end
  if (outcome.kind === 'stopped') return { fate: 'stopped', words: STOPPED_NOTHING_CHANGED, after: null, failure: null }
  if (outcome.kind === 'failed') return failedEnd(outcome.failure, outcome.sentence)
  if (outcome.kind === 'drafted') return { fate: 'open', words: end.words === '' ? null : end.words, after: null, failure: null }
  const note = noteOf(end, hadDraft)
  return { fate: 'no_change', words: note?.words ?? outcome.sentence, after: note?.after ?? null, failure: null }
}

/** A failure in the bar's words: never reached; declined by the provider (its own sentence under it); or its own. */
function failedEnd(failure: TurnFailure, sentence: string): ExchangeEnd {
  if (failure === 'unreachable') return { fate: 'failed', words: AUTO_UNREACHABLE, after: null, failure }
  if (failure === 'refused') return { fate: 'failed', words: PROVIDER_DECLINED, after: sentence, failure }
  return { fate: 'failed', words: sentence, after: null, failure }
}

/** `list` with the exchange `id` changed by `patch`. */
export function patched(list: readonly Exchange[], id: number, patch: Partial<Exchange>): readonly Exchange[] {
  return list.map((exchange) => (exchange.id === id ? { ...exchange, ...patch } : exchange))
}

/** The open exchange, or null. */
export function openOf(list: readonly Exchange[]): Exchange | null {
  return list.find((exchange) => exchange.fate === 'open') ?? null
}

/** `list` with its open exchange kept. */
export function keptOpen(list: readonly Exchange[]): readonly Exchange[] {
  return list.map((exchange) => (exchange.fate === 'open' ? { ...exchange, fate: 'kept' as const } : exchange))
}

/** The exchange the answer card shows: the latest, unless it was kept, undone or dismissed. */
export function cardOf(list: readonly Exchange[]): Exchange | null {
  const latest = list[list.length - 1]
  return latest !== undefined && CARD_FATES.has(latest.fate) && !latest.dismissed ? latest : null
}

/** "Earlier": every exchange but the card's, newest first. */
export function earlierOf(list: readonly Exchange[]): readonly Exchange[] {
  const card = cardOf(list)
  return list.filter((exchange) => exchange !== card).reverse()
}

/** What became of a sentence, in the Earlier list's words. */
export function fateWords(exchange: Exchange): string {
  if (exchange.fate === 'kept') return keptTiles(exchange.touched)
  if (exchange.fate !== 'failed') return FATE_WORDS[exchange.fate]
  if (exchange.failure === 'unreachable') return FATE_WORDS.unreachable
  return exchange.failure === 'refused' ? FATE_WORDS.refused : FATE_WORDS.failed
}

/** The words a part is named by: a tile's label, a section's title, a heading's words. */
const NAMING_KEYS = ['label', 'title', 'text'] as const

/**
 * A tile's label on `document`, or its id when it has none. A section or a heading, attached by its frame's "Ask
 * Auto" while the dashboard is changed by hand, is named by its title or its words.
 */
export function tileLabelOf(document: PageMessage | null, id: string): string {
  const part = document === null ? undefined : componentOf(document, id)
  const words = NAMING_KEYS.map((key) => part?.[key]).find((value) => isString(value) && value !== '')
  return isString(words) ? words : id
}
