'use client'

/**
 * PRD-293 US-409 — one Shopify sync (the catalog, or the order patterns): its status, read again every few
 * seconds while it runs (a start whose request the browser gave up on still shows when it ends), and starting
 * it. A run still "running" long after it began is taken as stuck, so it can be started again; so is a run
 * "running" with no start time that can be read, since nothing could ever say it ended.
 */
import { useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'

import { SYNC_NOT_STARTED } from './copy'
import { messageOf } from './refusal'

const POLL_MS = 5_000
const MS_PER_SECOND = 1_000

export interface SyncStatusLike {
  readonly status: 'never_synced' | 'running' | 'complete' | 'error'
  readonly started_at?: number
}

export interface SyncRun<T> {
  /** Undefined until read. */
  readonly status: T | undefined
  readonly loading: boolean
  readonly statusFailed: boolean
  retry(): void
  /** Running, and begun longer ago than a run takes, or with no start time that can be read. */
  readonly stuck: boolean
  readonly canStart: boolean
  readonly starting: boolean
  /** Why the last start did not happen; null otherwise. */
  readonly refused: string | null
  start(begin: (workspaceId: string) => Promise<T>): Promise<void>
}

/** Running, and begun longer ago than a run takes, or with no start time that can be read. */
export function isStuck(status: SyncStatusLike | undefined, stuckAfterSeconds: number, nowMs: number): boolean {
  if (status?.status !== 'running') return false
  const startedAt = status.started_at
  if (typeof startedAt !== 'number' || !Number.isFinite(startedAt)) return true
  return nowMs / MS_PER_SECOND - startedAt > stuckAfterSeconds
}

export function useSyncRun<T extends SyncStatusLike>(
  kind: string, workspaceId: string | null, read: (workspaceId: string) => Promise<T>, stuckAfterSeconds: number,
): SyncRun<T> {
  const client = useQueryClient()
  const key = ['settings', 'widget', 'sync', kind, workspaceId]
  const query = useQuery({
    queryKey: key,
    queryFn: () => read(workspaceId as string),
    enabled: workspaceId !== null,
    refetchOnWindowFocus: false,
    refetchInterval: (data: T | undefined) => (data?.status === 'running' ? POLL_MS : false),
  })
  const [starting, setStarting] = useState(false)
  const [refused, setRefused] = useState<string | null>(null)
  const status = query.data
  const running = status?.status === 'running'
  const stuck = isStuck(status, stuckAfterSeconds, Date.now())
  const start = async (begin: (workspaceId: string) => Promise<T>) => {
    if (workspaceId === null) return
    setStarting(true)
    setRefused(null)
    try {
      client.setQueryData(key, await begin(workspaceId))
    } catch (error) {
      setRefused(messageOf(error, SYNC_NOT_STARTED))
    } finally {
      setStarting(false)
    }
  }
  return {
    status,
    loading: workspaceId !== null && status === undefined && !query.isError,
    statusFailed: query.isError && !query.isFetching,
    retry: () => { void query.refetch() },
    stuck,
    canStart: workspaceId !== null && !starting && (!running || stuck),
    starting,
    refused,
    start,
  }
}
