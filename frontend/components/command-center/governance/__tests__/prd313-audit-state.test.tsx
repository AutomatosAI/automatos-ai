/** PRD-313 US-305 — the line above the audit log, and the check. */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

import type { AuditLogRow } from '@/lib/api-client'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast }))
vi.mock('@/lib/theme-host/api', () => ({ themeErrorMessage: (error: Error) => error.message }))

import { AuditStateLine, auditStateLines } from '../audit-state'
import { detailSummary } from '../audit-words'

const NOW = new Date('2026-12-22T12:00:00Z').getTime()
const good = {
  last_seal: { number: 4, sealed_at: '2026-12-22T11:59:00Z', signed: true }, not_sealed_since: '2026-12-22T11:59:30Z',
  last_check: { checked_at: '2026-12-20T03:00:00Z', intact: true, problems: {}, signing: true },
  rows_lost: 0, rows_lost_days: 30, holds: 0, waiting: 0, retention_days: 365,
}
const wrong = (state: object) => auditStateLines({ ...good, ...state }, NOW).filter((line) => line.isWrong).map((line) => line.text)

describe('the audit log\'s state', () => {
  beforeEach(() => vi.clearAllMocks())

  it('says nothing is wrong when nothing is', () => {
    expect(wrong({})).toEqual([])
    expect(auditStateLines(good, NOW).map((line) => line.text).slice(2)).toEqual(['No failed writes known', 'Kept 365 days'])
  })

  it('does not say that an unsigned log is as it was written', () => {
    const unsigned = { ...good, last_check: { ...good.last_check, signing: false } }
    expect(auditStateLines(unsigned, NOW)[1].text).toMatch(/nothing found, but there is no key to sign it$/)
  })

  it('says what is wrong', () => {
    expect(wrong({ not_sealed_since: '2026-12-22T11:00:00Z' })[0]).toMatch(/^Entries since .* are not sealed$/)
    expect(wrong({ last_check: { ...good.last_check, intact: false, problems: { missing: 2, altered: 1 } } })[0]).toMatch(/3 problems found$/)
    expect(wrong({ rows_lost: 1 })).toEqual(['1 entry could not be written in the last 30 days'])
  })

  it('counts the holds and what waits for them', () => {
    const lines = auditStateLines({ ...good, holds: 2, waiting: 1, last_check: null }, NOW).map((line) => line.text)
    expect(lines).toEqual(expect.arrayContaining(['2 legal holds', '1 erasure waits', 'Not checked yet']))
  })

  it('says who reads the feed, and who is behind', () => {
    const feed = { name: 'Monitoring', read_at: '2026-12-22T11:58:00Z', more_since: '2026-12-22T11:59:00Z' }
    expect(wrong({ feeds: [feed, { ...feed, more_since: null }] })).toEqual([])
    expect(auditStateLines({ ...good, feeds: [feed] }, NOW).map((line) => line.text)).toEqual(
      expect.arrayContaining([expect.stringMatching(/^“Monitoring” read the feed /)]))
    expect(wrong({ feeds: [{ ...feed, more_since: '2026-12-20T11:59:00Z' }] })[0]).toMatch(/^“Monitoring” has not read entries since /)
  })

  it('checks the log now, and reads its state again', async () => {
    api.get.mockResolvedValue(good)
    api.post.mockResolvedValue({ intact: false })
    render(<QueryClientProvider client={new QueryClient()}><AuditStateLine /></QueryClientProvider>)
    fireEvent.click(await screen.findByRole('button', { name: 'Check now' }))
    await waitFor(() => expect(api.get).toHaveBeenCalledTimes(2))
    expect(api.post).toHaveBeenCalledWith('/api/v1/governance/audit/verify')
    expect(toast.error).toHaveBeenCalled()
    expect(toast.success).not.toHaveBeenCalled()
  })

  it('is read again each time it is opened', async () => {
    api.get.mockResolvedValue(good)
    const client = new QueryClient({ defaultOptions: { queries: { staleTime: 60_000 } } })
    const open = () => render(<QueryClientProvider client={client}><AuditStateLine /></QueryClientProvider>)
    const first = open()
    await screen.findByText('Kept 365 days')
    first.unmount()
    open()
    await waitFor(() => expect(api.get).toHaveBeenCalledTimes(2))
  })

  it('says what a reader looked for', () => {
    const read = { action: 'audit:read', details: { filters: { thing: { type: 'end_user', id: 'a_13' }, actor_type: 'user' } } } as unknown as AuditLogRow
    expect(detailSummary(read)).toBe('History of end user a_13. Filtered by actor type')
    expect(detailSummary({ ...read, details: { filters: { thing: { type: 'task', id: '42' } } } })).toBe('History of ticket 42')
    expect(detailSummary({ ...read, details: { filters: {} } })).toBe('')
    expect(detailSummary({ ...read, details: { feed: true } })).toBe('The feed, every entry')
  })
})
