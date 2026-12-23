/**
 * A Mission's short title, for its page's heading and its browser tab: the name it was given, else the goal's first
 * sentence, cut at 90 characters so a whole brief never becomes a title. The full goal stays in its Overview.
 */
const MAX_TITLE_CHARS = 90
/** A full stop sooner than this ends an abbreviation, not the first sentence. */
const SHORTEST_SENTENCE = 15
const SENTENCE_END = /[.:!?]\s/

export function missionDisplayTitle(goal: string, config?: Record<string, unknown> | null): string {
  const configured = config?.name
  if (typeof configured === 'string' && configured.trim()) return configured.trim()
  const trimmed = (goal || '').trim()
  const firstStop = trimmed.search(SENTENCE_END)
  const clause = firstStop > SHORTEST_SENTENCE ? trimmed.slice(0, firstStop) : trimmed
  return clause.length > MAX_TITLE_CHARS ? `${clause.slice(0, MAX_TITLE_CHARS).trimEnd()}…` : clause
}
