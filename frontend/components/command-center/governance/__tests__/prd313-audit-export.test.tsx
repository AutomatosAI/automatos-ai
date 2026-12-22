/** PRD-313 US-302 — the export takes the chosen days, whole, and says why when the server refuses. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

const world = vi.hoisted(() => ({ ask: vi.fn(), download: vi.fn(), error: vi.fn(), success: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: { exportAuditLog: world.ask } }))
vi.mock('@/lib/download-text', () => ({ downloadBlob: world.download }))
vi.mock('sonner', () => ({ toast: { error: world.error, success: world.success } }))

import { AuditExport, EXPORT } from '../audit-export'
import { nextDay } from '../audit-words'

beforeEach(() => Object.values(world).forEach((each) => each.mockReset()))
afterEach(cleanup)

describe('the audit export', () => {
  it('asks for the chosen days, the last one whole', async () => {
    const file = new Blob(['zip'])
    world.ask.mockResolvedValue(file)
    render(<AuditExport from="2026-12-01" to="2026-12-31" />)
    fireEvent.click(screen.getByRole('button', { name: EXPORT }))
    await waitFor(() => expect(world.download).toHaveBeenCalledWith('audit-log-2026-12-31.zip', file))
    expect(world.ask).toHaveBeenCalledWith({
      since: new Date(2026, 11, 1).toISOString(), until: new Date(2027, 0, 1).toISOString(),
    })
  })

  it('asks for the whole log when no day is chosen', async () => {
    world.ask.mockResolvedValue(new Blob())
    render(<AuditExport from="" to="" />)
    fireEvent.click(screen.getByRole('button', { name: EXPORT }))
    await waitFor(() => expect(world.success).toHaveBeenCalled())
    expect(world.ask).toHaveBeenCalledWith({ since: undefined, until: undefined })
  })

  it.each([
    [413, 'an export holds at most 200,000 rows; ask for fewer days', 'an export holds at most 200,000 rows; ask for fewer days'],
    [500, 'Internal Server Error', 'Could not export the audit log.'],
  ])('on a %i it says what helps', async (status, message, said) => {
    world.ask.mockRejectedValue(Object.assign(new Error(message), { status }))
    render(<AuditExport from="" to="" />)
    fireEvent.click(screen.getByRole('button', { name: EXPORT }))
    await waitFor(() => expect(world.error).toHaveBeenCalledWith(said))
    expect(world.download).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: EXPORT })).toBeEnabled()
  })

  it('knows the next day over a month and a leap day', () => {
    expect([nextDay('2026-12-31'), nextDay('2028-02-28'), nextDay('')]).toEqual(['2027-01-01', '2028-02-29', ''])
  })
})
