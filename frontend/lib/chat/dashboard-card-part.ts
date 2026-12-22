/**
 * PRD-300 (owner's decision of 13 Dec 2026) — the `dashboard_card@1` part: the one dashboard tile Auto drew under a
 * reply (`platform_show_dashboard_tile`), read off the wire with checks, as ./turn-parts.ts reads the other parts.
 *
 * The contract, exactly (the backend writes it, consumers/chatbot/turn_parts.py; nothing else changes it):
 * `{type: 'dashboard_card@1', title, described_as, document}`, one card per reply, at most 16 KiB of compact JSON.
 * - `title`: 1 to 120 characters (trimmed here).
 * - `described_as`: the person's own sentence, at most 2,000 characters, or null (blank text reads as null).
 * - `document`: one A2UI 1.0 `createSurface` message on core's catalogue holding layout and feed definitions only: a
 *   root `Stack` with one tile under it, and that tile's one feed in `metadata.extensions.app_automatos_feeds`. No data
 *   model: a part never carries figures.
 * A part that is not all of that is left out, never thrown on. The server checks the document again, in full, every
 * time the card asks for its figures (`POST /api/dashboards/draft`). Nothing here mutates what it reads.
 */
import { NAME_PATTERN, ROOT_ID, TEXT_MAX } from '@/lib/a2ui/limits'
import { childrenOf, feedKeyOf, feedsOf, isTile, rootOf } from '@/lib/dashboards/document'
import { parsePageMessage } from '@/lib/dashboards/parse-page'
import type { PageMessage } from '@/lib/dashboards/types'
import { recordOf } from '@/lib/proactive/wire'
import type { TurnDashboardCard } from '@/types'

export const DASHBOARD_CARD_PART = 'dashboard_card@1'
/** The most a card part may weigh, as compact JSON: the server's bound (`dashboard_card.CARD_MAX_BYTES`). */
export const DASHBOARD_CARD_MAX_BYTES = 16 * 1024
/** The longest title a card is drawn with: the server's bound. */
export const DASHBOARD_CARD_TITLE_MAX = 120
/** The longest sentence a card keeps: a dashboard's `described_as` bound. */
export const DASHBOARD_CARD_SAID_MAX = TEXT_MAX
/** A card's document holds its root and one tile, and the tile's one feed. */
const CARD_COMPONENTS = 2
const CARD_FEEDS = 1
const ROOT_COMPONENT = 'Stack'

const encoder = new TextEncoder()

/** The size of a value as compact JSON, in bytes. */
function bytesOf(value: unknown): number {
  return encoder.encode(JSON.stringify(value)).length
}

/** Some trimmed text of 1 to `max` characters, or undefined. */
function textOf(value: unknown, max: number): string | undefined {
  if (typeof value !== 'string') return undefined
  const text = value.trim()
  const length = [...text].length
  return length >= 1 && length <= max ? text : undefined
}

/** The sentence: some text within the bound, null for null, absent or blank; undefined (a bad part) otherwise. */
function saidOf(value: unknown): string | null | undefined {
  if (value === undefined || value === null) return null
  if (typeof value !== 'string') return undefined
  return value.trim() === '' ? null : textOf(value, DASHBOARD_CARD_SAID_MAX)
}

/** True when the document is one root Stack holding one tile, whose feed is the page's one feed. */
function holdsOneTile(document: PageMessage): boolean {
  const surface = document.createSurface
  if (surface.dataModel !== undefined || surface.components.length !== CARD_COMPONENTS) return false
  const root = rootOf(document)
  const children = root === undefined ? [] : childrenOf(root)
  if (root?.component !== ROOT_COMPONENT || children.length !== 1) return false
  const tile = surface.components.find((component) => component.id === children[0])
  if (tile === undefined || tile.id === ROOT_ID || !isTile(tile) || !NAME_PATTERN.test(tile.id)) return false
  const feeds = feedsOf(document)
  const key = feedKeyOf(tile)
  return Object.keys(feeds).length === CARD_FEEDS && key !== null && feeds[key] !== undefined
}

/** The card a `dashboard_card@1` part holds; undefined for any other value and for a part that breaks the contract. */
export function dashboardCardOfPart(value: unknown): TurnDashboardCard | undefined {
  const part = recordOf(value)
  if (part?.type !== DASHBOARD_CARD_PART || bytesOf(part) > DASHBOARD_CARD_MAX_BYTES) return undefined
  const title = textOf(part.title, DASHBOARD_CARD_TITLE_MAX)
  const describedAs = saidOf(part.described_as)
  const document = parsePageMessage(part.document)
  if (title === undefined || describedAs === undefined || document === null || !holdsOneTile(document)) return undefined
  return Object.freeze({ title, describedAs, document })
}

/** The card a list of parts holds: the last good one (one card per reply), or undefined. */
export function dashboardCardOfParts(parts: readonly unknown[]): TurnDashboardCard | undefined {
  return parts.map(dashboardCardOfPart).filter((card): card is TurnDashboardCard => card !== undefined).at(-1)
}
