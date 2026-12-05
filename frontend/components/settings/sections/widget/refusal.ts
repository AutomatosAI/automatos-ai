/**
 * PRD-293 US-409 — the sentence for an action that did not happen (a test, a sync): the server's own when it
 * refused with a reason written for the person (a 4xx), otherwise the caller's line, so a transport or a
 * server error's text never reaches the screen. The error itself goes to the console.
 */
import { refusalOf } from '@/components/shared/page/draft/draft-model'

export function messageOf(error: unknown, fallback: string): string {
  console.error('[settings widget] an action did not happen', error)
  return refusalOf(error) ?? fallback
}
