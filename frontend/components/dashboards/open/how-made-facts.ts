/**
 * PRD-300 §5.13 (US-212, US-216) — what "How this is made" is given for one tile of an open dashboard: its label and
 * kind from the shown message, and its feed's state from the latest `/data` when it holds the tile's feed, else from
 * the read's own data model. Pure.
 */
import { tileFactsOf, type TileFacts } from '@/components/dashboards/tiles/components-page/tile-lookup'
import { componentOf, feedKeyOf } from '@/lib/dashboards/document'
import type { DashboardData, PageMessage } from '@/lib/dashboards/types'

/** The tile `id`'s facts with its latest feed state, or null when the shown message holds no tile by that id. */
export function howMadeFacts(messages: readonly PageMessage[], data: DashboardData | undefined, id: string): TileFacts | null {
  const facts = tileFactsOf(messages, id)
  if (facts === null) return null
  const component = messages[0] === undefined ? undefined : componentOf(messages[0], id)
  const key = component === undefined ? null : feedKeyOf(component)
  const latest = key === null ? undefined : data?.feeds[key]
  return { ...facts, feed: latest ?? facts.feed }
}
