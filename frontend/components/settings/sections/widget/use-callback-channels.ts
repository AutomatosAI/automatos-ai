'use client'

/**
 * PRD-293 US-409 — the workspace's channels a callback can go to (`GET /api/channels`, kept to the callback
 * platforms), as one state per platform: the first connection of each platform wins. A failed read is said in
 * words with Retry, never shown as "not connected" alone.
 */
import { useQuery } from '@tanstack/react-query'

import { listCallbackChannels } from '@/lib/sites/api'

export interface CallbackChannels {
  /** Each connected platform's state (`active`, `inactive`, `error`…); empty until read. */
  readonly states: ReadonlyMap<string, string>
  /** The read has answered. */
  readonly ready: boolean
  readonly failed: boolean
  retry(): void
}

export function useCallbackChannels(): CallbackChannels {
  const channels = useQuery({
    queryKey: ['settings', 'widget', 'callback-channels'],
    queryFn: listCallbackChannels,
    refetchOnWindowFocus: false,
  })
  const states = new Map<string, string>()
  for (const channel of channels.data ?? []) {
    if (!states.has(channel.platform)) states.set(channel.platform, channel.status)
  }
  return {
    states,
    ready: channels.data !== undefined,
    failed: channels.isError && !channels.isFetching,
    retry: () => { void channels.refetch() },
  }
}
