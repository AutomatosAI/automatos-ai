/**
 * PRD-284 US-301 — the review's report note names the edition: the enterprise edition's note, never "Local
 * edition", on an enterprise install, and the local edition's note on a local one.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn(), delete: vi.fn(), request: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import { ENTERPRISE_REVIEW_NOTE, LOCAL_REVIEW_NOTE } from '../review-words'

const SAMPLE_REPORT = {
  id: 'pkg-1',
  digest: 'a'.repeat(64),
  status: 'pending',
  reportNote: null,
} as never

async function renderFor(edition: 'enterprise' | 'local') {
  vi.resetModules()
  vi.doMock('@/lib/edition-name', () => ({ isEnterprise: edition === 'enterprise', resolveEdition: () => edition }))
  const { ReportNoteSection } = await import('@/components/admin/themes/report-note-form')
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <ReportNoteSection report={SAMPLE_REPORT} hosted={false} />
    </QueryClientProvider>,
  )
}

afterEach(() => {
  cleanup()
  vi.doUnmock('@/lib/edition-name')
})

describe('ReportNoteSection — enterprise vs local edition copy (US-301)', () => {
  it('shows ENTERPRISE_REVIEW_NOTE in enterprise edition and LOCAL_REVIEW_NOTE in local edition', async () => {
    await renderFor('enterprise')
    expect(screen.getByTestId('theme-local-review')).toHaveTextContent(ENTERPRISE_REVIEW_NOTE)
    expect(screen.getByTestId('theme-local-review')).not.toHaveTextContent('Local edition')
    cleanup()

    await renderFor('local')
    expect(screen.getByTestId('theme-local-review')).toHaveTextContent(LOCAL_REVIEW_NOTE)
  })
})
