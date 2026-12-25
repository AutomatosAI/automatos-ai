/** Approving several plugins at once: when one is refused, the queue is read again and the reason stays on the page. */
import type { ReactNode } from 'react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const request = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { request } }))
vi.mock('@/lib/auth-edition', () => ({ isRouteAvailableInEdition: () => true }))
vi.mock('@/hooks/use-page-api', () => ({ usePageAPI: () => undefined }))
vi.mock('@/components/layout/main-layout', () => ({ MainLayout: ({ children }: { children: ReactNode }) => <div>{children}</div> }))
vi.mock('@/components/local/saas-only-notice', () => ({ SaasOnlyNotice: () => null }))
vi.mock('@/components/admin/plugins/reject-plugins-question', () => ({ RejectPluginsQuestion: () => null }))
vi.mock('@/components/shared', () => ({
  PageHeader: ({ actions }: { actions: ReactNode }) => <div>{actions}</div>,
  StatsBar: () => null,
}))

import AdminPluginsPendingPage from '../page'

const plugin = (id: string) => ({
  id, slug: id, name: `Plugin ${id}`, version: '1.0.0', description: null, source_type: null, security_status: 'pending',
  created_at: null, risk_score: null, static_findings_count: 0, llm_summary: null,
})

beforeEach(() => request.mockReset())
afterEach(cleanup)

describe('approving all the selected plugins', () => {
  it('keeps the reason on the page after the queue was read again, and says how many were approved', async () => {
    let waiting = [plugin('a'), plugin('b')]
    request.mockImplementation(async (path: string) => {
      if (path === '/api/admin/plugins/a/approve') { waiting = [plugin('b')]; return {} }
      if (path === '/api/admin/plugins/b/approve') throw new Error('Plugin is blocked.')
      return { items: waiting, total: waiting.length, page: 1, limit: 20 }
    })
    render(<AdminPluginsPendingPage />)
    await screen.findByText('Plugin a')
    fireEvent.click(screen.getAllByRole('checkbox')[0])
    fireEvent.click(screen.getByRole('button', { name: 'Approve All' }))

    expect(await screen.findByText('1 of 2 approved. Plugin is blocked.')).toBeInTheDocument()
    await waitFor(() => expect(screen.queryByText('Plugin a')).toBeNull())
    expect(screen.getByText('Plugin b')).toBeInTheDocument()
  })
})
