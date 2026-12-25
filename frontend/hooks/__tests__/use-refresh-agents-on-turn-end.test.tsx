/** The agent page is not polled: when a turn in Auto's floating panel ends, the agent behind it is read again. */
import React from 'react'
import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query'
import { renderHook, waitFor } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

import { AGENTS_KEY } from '@/hooks/agent-roster'
import { useRefreshAgentsOnTurnEnd } from '@/hooks/use-refresh-history-on-turn-end'
import type { ChatStatus } from '@/lib/chat/chat-status'

it('reads the agent on screen again when a turn ends, and nothing while it runs', async () => {
  const readAgent = vi.fn().mockResolvedValue({ name: 'Ops' })
  const client = new QueryClient({ defaultOptions: { queries: { staleTime: 60_000, retry: false } } })
  const { rerender } = renderHook(
    ({ status }: { status: ChatStatus }) => {
      useRefreshAgentsOnTurnEnd(status)
      return useQuery({ queryKey: [...AGENTS_KEY, '12'], queryFn: readAgent })
    },
    {
      initialProps: { status: 'idle' as ChatStatus },
      wrapper: ({ children }: { children: React.ReactNode }) => (
        <QueryClientProvider client={client}>{children}</QueryClientProvider>
      ),
    },
  )
  await waitFor(() => expect(readAgent).toHaveBeenCalledTimes(1))

  rerender({ status: 'streaming' })
  expect(readAgent).toHaveBeenCalledTimes(1)
  rerender({ status: 'idle' })
  await waitFor(() => expect(readAgent).toHaveBeenCalledTimes(2))
})
