/**
 * Analytics opens on Overview without the code of the other tabs (three of them bring the chart library); a tab's
 * code comes when it is opened, and until then a skeleton of the tab stands in its place.
 */
import type { ComponentType } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

const loaded = vi.hoisted(() => ({ tabs: [] as string[] }))
const address = vi.hoisted(() => ({ query: '' }))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ replace: vi.fn() }),
  useSearchParams: () => new URLSearchParams(address.query),
}))
// next/dynamic as React.lazy: the module loads when the component first renders.
vi.mock('next/dynamic', async () => {
  const { createElement, lazy, Suspense } = await import('react')
  return {
    default: (load: () => Promise<ComponentType<Record<string, unknown>>>, options?: { loading?: ComponentType }) => {
      const Lazy = lazy(async () => ({ default: await load() }))
      return function Dynamic(props: Record<string, unknown>) {
        return createElement(Suspense, { fallback: options?.loading ? createElement(options.loading) : null }, createElement(Lazy, props))
      }
    },
  }
})
vi.mock('@/contexts/role-context', () => ({ useSystemRole: () => ({ isSuperAdmin: false }) }))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: {} }) }))
vi.mock('@/lib/api-client', () => ({
  apiClient: { request: vi.fn() }, getAdminWorkspaceOverride: () => null, setAdminWorkspaceOverride: vi.fn(),
}))
vi.mock('../analytics-overview', () => ({ AnalyticsOverview: () => <div>OverviewBody</div> }))
vi.mock('../analytics-agents', () => { loaded.tabs.push('agents'); return { AnalyticsAgents: () => <div>AgentsBody</div> } })
vi.mock('../analytics-workflows', () => { loaded.tabs.push('workflows'); return { AnalyticsWorkflows: () => null } })
vi.mock('../analytics-documents', () => { loaded.tabs.push('documents'); return { AnalyticsDocuments: () => null } })
vi.mock('../analytics-costs', () => {
  loaded.tabs.push('costs')
  return { AnalyticsCosts: ({ days }: { days: number }) => <div>{`Costs of ${days} days`}</div> }
})
vi.mock('../analytics-composio', () => { loaded.tabs.push('tools'); return { AnalyticsComposio: () => null } })
vi.mock('../analytics-admin', () => { loaded.tabs.push('admin'); return { AnalyticsAdmin: () => null } })

import { AnalyticsPage } from '../analytics-page'

function draw() {
  render(<QueryClientProvider client={new QueryClient()}><AnalyticsPage /></QueryClientProvider>)
}

it("opens on Overview with no other tab's code, then loads the one that is opened", async () => {
  draw()
  expect(screen.getByText('OverviewBody')).toBeInTheDocument()
  expect(loaded.tabs).toEqual([])
  cleanup()

  address.query = 'tab=costs'
  draw()
  expect(screen.getByRole('status', { name: 'Loading' })).toBeInTheDocument()
  expect(await screen.findByText('Costs of 30 days')).toBeInTheDocument()
  expect(screen.queryByRole('status', { name: 'Loading' })).toBeNull()
  expect(loaded.tabs).toEqual(['costs'])
})
