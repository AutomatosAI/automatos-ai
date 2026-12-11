/**
 * PRD-300 §5.13 (US-216, US-218) — what "How this is made" needs about one tile, found in the page messages it is
 * drawn from: its label, its kind, its feed's state in the message's data model, and a list's status colours (D22). Pure.
 */
import { isString } from '@/lib/described-pages/guards'
import { componentOf, feedKeyOf, isTile } from '@/lib/dashboards/document'
import { feedStatesOfMessage } from '@/lib/dashboards/parse-page'
import { tonesOf, type ToneEntry } from '@/lib/dashboards/status-tones'
import type { TileComponentName } from '@/lib/a2ui/limits'
import type { FeedState, PageMessage } from '@/lib/dashboards/types'

export interface TileFacts {
  readonly label: string
  readonly kind: TileComponentName
  readonly feed: FeedState | undefined
  /** A list's status colours as the page holds them; none for any other tile. */
  readonly tones: readonly ToneEntry[]
}

/** The tile `id` of the first message that holds it, or null when none holds a tile by that id. */
export function tileFactsOf(messages: readonly PageMessage[], id: string): TileFacts | null {
  for (const message of messages) {
    const component = componentOf(message, id)
    if (component === undefined || !isTile(component) || !isString(component.label)) continue
    const key = feedKeyOf(component)
    const feeds = feedStatesOfMessage(message)
    const feed = key === null ? undefined : feeds?.[key]
    return { label: component.label, kind: component.component, feed, tones: tonesOf(component.tones) }
  }
  return null
}
