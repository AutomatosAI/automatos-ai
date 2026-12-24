/**
 * The ticket the viewer shows, read in full each time it opens (GET /api/v1/tasks/{id}): the board's cards leave the
 * result out and cut long descriptions. Until that answer lands, and if it never does, the card's own fields show.
 *
 * The read sits under the board's keys, so a change made in the viewer or pushed by the board's stream reads it again;
 * while the ticket runs it is also read every few seconds, for what its session reports in between. Nothing is kept
 * once the viewer closes: a ticket opened again never shows what it was last time. The answer has no icon for the
 * ticket's agent, so it is put on here, as the board does for its cards.
 */
import { useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import { boardQueryKeys, fetchBoardTask, useTicketIcons } from '@/hooks/use-board-tasks'
import type { BoardTask } from '@/types/board'
import type { ReadFailure } from './awaited-result'

/** How often a running ticket is read again. */
export const LIVE_TASK_REFETCH_MS = 5000

export function useLiveTask(task: BoardTask | null): (BoardTask & ReadFailure) | null {
  const id = task?.id ?? ''
  const withIcon = useTicketIcons()
  const { data, isError } = useQuery({
    queryKey: boardQueryKeys.opened(id),
    queryFn: () => fetchBoardTask(id),
    enabled: id !== '',
    cacheTime: 0,
    staleTime: 0,
    refetchInterval: (latest) => ((latest?.status ?? task?.status) === 'in_progress' ? LIVE_TASK_REFETCH_MS : false),
  })

  return useMemo(() => {
    if (!task) return null
    if (data) return withIcon(data)
    return isError ? { ...withIcon(task), read_failed: true } : withIcon(task)
  }, [task, data, isError, withIcon])
}
