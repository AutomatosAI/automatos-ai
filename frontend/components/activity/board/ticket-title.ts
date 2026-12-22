/**
 * PRD-315 2.23: a failed ticket's title, without the error it repeats.
 *
 * A ticket filed about a failure is named after it ("Review the morning check — The model refused the request"). When
 * its own run then failed the same way, the viewer showed the sentence twice: in the title, and in the error box
 * under it. The box keeps the error and the title ends before it. The board's card keeps the whole name.
 */
import type { BoardTask } from '@/types/board'

/** What a ticket's name puts between its subject and what was found (services/heartbeats/auto_review.py). */
const JOIN = ' — '
/** A shorter ending is words of the title, not a copy of the error. */
const SHORTEST_COPY = 20

export function viewerTitle(task: Pick<BoardTask, 'name' | 'status' | 'error_message'>): string {
  const error = task.error_message?.trim()
  const at = task.name.indexOf(JOIN)
  if (task.status !== 'failed' || !error || at <= 0) return task.name
  // A long name is cut to length, so its ending may be only the start of the error.
  const ending = task.name.slice(at + JOIN.length).trim()
  return ending.length >= SHORTEST_COPY && error.startsWith(ending) ? task.name.slice(0, at) : task.name
}
