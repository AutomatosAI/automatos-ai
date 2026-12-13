/**
 * PRD-300 (owner's decision of 13 Dec 2026; the lead's ruling 3) — when a dashboard tile in the chat reads its figures.
 * The rule lives here, in one function and the constants above it, so it changes in one place:
 *
 * - a card whose feeds are only core or module reads reads them when it comes into view;
 * - a card that reads a connected app (a `tool` feed) reads on view only within 24 hours of the reply; after that it
 *   waits for "Show the figures" (one press, one read), as each read of a connected app is a trial the workspace's
 *   hourly budget counts;
 * - a read is kept 5 minutes; never read again on a timer, on focus or on reconnecting.
 *
 * A reply with no time yet is the one being streamed now, so it is fresh. A time that cannot be read is treated as old:
 * a connected app is never read without a press when the reply's age is not known. Pure.
 */
import { hasToolFeed } from './document'
import type { PageMessage } from './types'

/** How long a card's figures are kept before coming into view again reads them again. */
export const CARD_FIGURES_STALE_MS = 5 * 60_000
/** How long after the reply a card that reads a connected app still reads when it comes into view. */
export const APP_CARD_READS_ON_VIEW_MS = 24 * 60 * 60_000

/** `on_view`: the card reads when it comes into view; `on_press`: it waits for "Show the figures". */
export type CardRead = 'on_view' | 'on_press'

/** When a card with `document`, on a reply made at `repliedAt` (ISO; undefined while streaming), reads at `now`. */
export function whenCardReads(document: PageMessage, repliedAt: string | undefined, now: number): CardRead {
  if (!hasToolFeed(document) || repliedAt === undefined) return 'on_view'
  const at = Date.parse(repliedAt)
  if (Number.isNaN(at)) return 'on_press'
  return now - at <= APP_CARD_READS_ON_VIEW_MS ? 'on_view' : 'on_press'
}

/** The time a message was made, when it carries one as text (a saved message's `createdAt`). */
export function repliedAtOf(message: unknown): string | undefined {
  if (message === null || typeof message !== 'object') return undefined
  const at = (message as { readonly createdAt?: unknown }).createdAt
  return typeof at === 'string' ? at : undefined
}
