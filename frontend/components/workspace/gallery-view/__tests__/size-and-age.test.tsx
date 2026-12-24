/**
 * A Deliverable's size and age read on its card and its row as they do everywhere else in the app.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

vi.mock('@/components/widgets/FileWidget/FilePreview', () => ({
  useAuthenticatedBlobUrl: () => ({ src: null, error: null }),
}))
vi.mock('@/components/deliverables/deliverable-artwork', () => ({
  DeliverableArtwork: () => <div data-testid="artwork" />,
}))

import type { Deliverable } from '@/hooks/use-deliverables-api'
import { DeliverableCard } from '../deliverable-card'
import { DeliverableRow } from '../deliverable-row'

const NOW = new Date('2026-10-05T12:00:00Z')
const REPORT = {
  id: '5f0c2a8e-2b7d-4c55-9a51-0d6f1e2b2981',
  artifact_type: 'document',
  source_type: 'task',
  title: 'Harbour report',
  agent_name: 'Ledger',
  created_at: '2026-10-05T10:00:00Z',
  file_size_bytes: 12288,
  preview_url: null,
  thumbnail_url: null,
} as unknown as Deliverable

beforeEach(() => {
  vi.useFakeTimers()
  vi.setSystemTime(NOW)
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

describe.each([['card', DeliverableCard], ['row', DeliverableRow]] as const)('the %s', (_name, View) => {
  it('says the size and the age in the shared form', () => {
    render(<View deliverable={REPORT} />)
    expect(screen.getByText('12.0 KB')).toBeInTheDocument()
    expect(screen.getByText('2h ago')).toBeInTheDocument()
  })

  it('says no size when the file has none recorded', () => {
    render(<View deliverable={{ ...REPORT, file_size_bytes: null }} />)
    expect(screen.queryByText(/ (B|KB|MB)$/)).toBeNull()
  })
})
