/**
 * PRD-290 §4.3 (D17) — the words and links of one of an agent's asks, as `GET /api/rooms/asks?agent_id=` lists it
 * (PRD-289 US-205). The four states read as the room reads them (lib/rooms/ask-copy.ts); a state this page does
 * not know shows as it came.
 */
import { askStateLabel } from '@/lib/rooms/ask-copy'
import { ROOM_PARAM, ROOMS_HREF } from '@/lib/rooms/constants'
import type { AgentAsk, AgentAsksPage } from '@/lib/rooms/types'
import { ASKED, ASKED_BY } from './activity-copy'

/** waiting, answered, refused, timed out; anything else as it is. */
export function askStateWord(state: string): string {
  return askStateLabel(state) ?? state
}

/** "Asked" when this agent asked; "Asked by" when it was asked. */
export function askDirectionWord(direction: AgentAsk['direction']): string {
  return direction === 'sent' ? ASKED : ASKED_BY
}

/** The room's address on the Rooms page: `/rooms?room=<id>`. */
export function roomHref(roomId: string): string {
  return `${ROOMS_HREF}?${ROOM_PARAM}=${encodeURIComponent(roomId)}`
}

/** Every ask of the pages read so far, newest first, each once (a page boundary may repeat one). */
export function asksOf(pages: readonly AgentAsksPage[]): readonly AgentAsk[] {
  const seen = new Set<string>()
  return pages.flatMap((page) => page.asks).filter((ask) => {
    if (seen.has(ask.id)) return false
    seen.add(ask.id)
    return true
  })
}
