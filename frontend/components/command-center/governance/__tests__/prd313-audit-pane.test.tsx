/**
 * PRD-313 US-301 — the audit log is the one place to look: one thing's history from its own page, what one person or
 * agent did, and an erased person shown as erased.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'

import type { AuditLogRow } from '@/lib/api-client'

const world = vi.hoisted(() => ({ query: '', log: vi.fn() }))
vi.mock('next/navigation', () => ({ useSearchParams: () => new URLSearchParams(world.query) }))
vi.mock('@/hooks/use-governance', () => ({
  useGovernanceAuditLog: world.log,
  useAuditWho: () => ({ data: { people: [{ id: 7, name: 'Ada' }], agents: [{ id: 12, name: 'Scout' }] } }),
}))

import { AuditPane } from '../audit-pane'
import { auditHistoryHref } from '../audit-history'
import { dayEdge, detailSummary, totalWords } from '../audit-words'

function row(over: Partial<AuditLogRow> = {}): AuditLogRow {
  return {
    id: 1, created_at: '2026-12-22T09:00:00', actor_type: 'agent', user_id: 7, person: 'Ada', agent: 'Scout',
    action: 'agent:updated', resource_type: 'agent', resource_id: '13', resource_name: 'Invoice Desk',
    details: { agent_id: 12, changed: ['model_config', 'name'] }, actor_erased: false, content_erased: false, ...over,
  }
}

const asked = () => world.log.mock.calls[world.log.mock.calls.length - 1][0]
const show = (rows: AuditLogRow[], total = rows.length) =>
  world.log.mockReturnValue({ data: { rows, total, limit: 25, offset: 0 }, isLoading: false, isError: false, error: null })

beforeEach(() => {
  world.query = ''
  world.log.mockReset()
  show([row()])
})
afterEach(cleanup)

describe('the audit log', () => {
  it('opens on one thing from a link, and can be widened again', () => {
    world.query = auditHistoryHref('agent', 13, 'Invoice Desk').split('?')[1]
    render(<AuditPane />)
    expect(asked()).toMatchObject({ resource_type: 'agent', resource_id: '13' })
    expect(screen.getByTestId('audit-thing')).toHaveTextContent('History of Invoice Desk')
    fireEvent.click(screen.getByTestId('audit-thing'))
    expect(asked().resource_id).toBeUndefined()
  })

  it('says who did it and what changed', () => {
    render(<AuditPane />)
    const cells = within(screen.getAllByRole('row')[1]).getAllByRole('cell')
    expect(cells[1]).toHaveTextContent('AgentScoutAda')
    expect(cells[4]).toHaveTextContent('Changed model config, name')
  })

  it('narrows to a person, an agent or a thing from its row', () => {
    render(<AuditPane />)
    fireEvent.click(screen.getByRole('button', { name: 'Only what Ada did' }))
    fireEvent.click(screen.getByRole('button', { name: 'Only what Scout did' }))
    fireEvent.click(screen.getByRole('button', { name: 'The history of Invoice Desk' }))
    expect(asked()).toMatchObject({ person: 7, agent: 12, resource_type: 'agent', resource_id: '13', offset: 0 })
    expect(screen.getByLabelText('Filter by person')).toHaveValue('7')
  })

  it('narrows by the filters, whole days in the reader\'s time zone', () => {
    render(<AuditPane />)
    fireEvent.change(screen.getByLabelText('Filter by person'), { target: { value: '7' } })
    fireEvent.change(screen.getByLabelText('Filter by agent'), { target: { value: '12' } })
    fireEvent.change(screen.getByLabelText('From'), { target: { value: '2026-12-01' } })
    fireEvent.change(screen.getByLabelText('To'), { target: { value: '2026-12-02' } })
    expect(asked()).toMatchObject({
      person: 7, agent: 12, since: new Date(2026, 11, 1).toISOString(), until: new Date(2026, 11, 2, 23, 59, 59, 999).toISOString(),
    })
    fireEvent.change(screen.getByLabelText('Filter by person'), { target: { value: '' } })
    expect(asked().person).toBeUndefined()
  })

  it('goes back to the first page when a filter changes', () => {
    show([row()], 60)
    render(<AuditPane />)
    fireEvent.click(screen.getByRole('button', { name: 'Next' }))
    expect(asked().offset).toBe(25)
    fireEvent.change(screen.getByLabelText('Filter by action'), { target: { value: 'agent:' } })
    expect(asked()).toMatchObject({ action_prefix: 'agent:', offset: 0 })
  })

  it('shows an erased person as erased, with nothing to press', () => {
    show([row({ person: null, user_id: null, agent: null, actor_type: 'user', actor_erased: true, content_erased: true, resource_id: null, resource_name: null, details: {} })])
    render(<AuditPane />)
    const cells = within(screen.getAllByRole('row')[1]).getAllByRole('cell')
    expect(cells[1]).toHaveTextContent('UserErased')
    expect(cells[4]).toHaveTextContent('Erased')
    expect(within(screen.getByRole('table')).queryByRole('button')).toBeNull()
  })
})

describe('its words', () => {
  it('keeps a reason before the fields that changed', () => {
    expect(detailSummary(row({ details: { reason: 'too costly', changed: ['name'] } }))).toBe('too costly')
    expect(detailSummary(row({ details: { changed: 'name' } }))).toBe('')
  })

  it('says a long log is longer than was counted, and ignores half a date', () => {
    expect([totalWords(12), totalWords(10_001)]).toEqual(['12', '10,000+'])
    expect([dayEdge('', 'start'), dayEdge('2026-', 'end')]).toEqual([undefined, undefined])
  })
})
