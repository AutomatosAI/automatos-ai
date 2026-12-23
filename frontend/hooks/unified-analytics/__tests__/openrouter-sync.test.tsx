/** PRD-315 6.6: syncing OpenRouter's calls reads the spend again, for every range the page has been on. */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ request: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api, getAdminWorkspaceOverride: () => null }))

import { unifiedAnalyticsKeys, useTriggerOpenRouterSync } from '../../use-unified-analytics'

const SPEND = [
  unifiedAnalyticsKeys.costs(7),
  unifiedAnalyticsKeys.costs(30),
  unifiedAnalyticsKeys.dailyCostByModel('30d'),
  unifiedAnalyticsKeys.costProjections('30d'),
  unifiedAnalyticsKeys.openrouterCredits(),
]

describe('useTriggerOpenRouterSync', () => {
  it('has the spend read again, and leaves the other tabs alone', async () => {
    api.request.mockResolvedValue({ synced: 3, skipped: 0 })
    const client = new QueryClient()
    const agents = unifiedAnalyticsKeys.agents(30)
    for (const key of [...SPEND, agents]) client.setQueryData(key, {})
    const { result } = renderHook(() => useTriggerOpenRouterSync(), {
      wrapper: ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
    })

    await act(async () => { await result.current.mutateAsync() })

    for (const key of SPEND) expect(client.getQueryState(key)?.isInvalidated).toBe(true)
    expect(client.getQueryState(agents)?.isInvalidated).toBe(false)
  })
})
