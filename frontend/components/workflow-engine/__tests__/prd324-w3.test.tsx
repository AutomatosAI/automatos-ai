/** PRD-324 Wave 3 (US-304): wait_for_signal cards, Composio governance badges, and by:event / by:alert panels. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'

const page = vi.hoisted(() => ({ request: vi.fn(), canAct: true }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }), useSearchParams: () => new URLSearchParams() }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: page.request, getBaseUrl: () => 'https://api.example.com' } }))
vi.mock('@/components/command-center/use-can-act', () => ({ useCanAct: () => page.canAct }))

import { WorkflowMap } from '@/components/workflow-map/workflow-map'
import type { ByItself, Picture, Workflow } from '@/types/workflows'
import { StartsByItself } from '../by-itself'
import { show, WORKFLOW } from './stand-ins'

const W3_PICTURE: Picture = {
  head: {
    title: 'Event intake',
    name: 'event-intake',
    about: [{ text: 'Ticket ' }, { fact: 'ticket_id' }],
    starts: 'An event starts it',
    given: [],
    facts: [{ name: 'ticket_id', label: 'ticket id', kind: 'text', says: 'text' }],
  },
  cards: [
    {
      id: 'read-crm',
      kind: 'check',
      title: 'Lookup customer',
      after: [],
      changes: false,
      unapproved: false,
      account: 'acme-crm',
      scope_tier: 'read_only',
      place: { row: 0, column: 0 },
      lines: [{ sort: 'does', parts: [{ text: 'Fetch profile' }] }],
    },
    {
      id: 'wait-reply',
      kind: 'wait_for_signal',
      title: 'Wait for vendor reply',
      after: ['read-crm'],
      changes: false,
      unapproved: false,
      place: { row: 1, column: 0 },
      lines: [{ sort: 'when', parts: [{ text: 'Event vendor.replied matches ticket_id' }] }],
    },
    {
      id: 'update-billing',
      kind: 'check',
      title: 'Issue credit',
      after: ['wait-reply'],
      changes: true,
      unapproved: false,
      account: 'billing-prod',
      scope_tier: 'write_approved',
      place: { row: 2, column: 0 },
      lines: [{ sort: 'acts', parts: [{ text: 'Post credit memo' }] }],
    },
    {
      id: 'fallback-write',
      kind: 'check',
      title: 'Tag ticket',
      after: ['wait-reply'],
      changes: true,
      unapproved: false,
      account: 'support-desk',
      place: { row: 2, column: 1 },
      lines: [{ sort: 'acts', parts: [{ text: 'Add escalation label' }] }],
    },
    {
      id: 'standard-write',
      kind: 'check',
      title: 'Post status update',
      after: ['wait-reply'],
      changes: true,
      unapproved: false,
      account: 'slack-ops',
      scope_tier: 'standard',
      place: { row: 2, column: 2 },
      lines: [{ sort: 'acts', parts: [{ text: 'Send channel message' }] }],
    },
    {
      id: 'plain-check',
      kind: 'check',
      title: 'Internal check',
      after: ['read-crm'],
      changes: false,
      unapproved: false,
      place: { row: 1, column: 1 },
      lines: [{ sort: 'does', parts: [{ text: 'Compute SLA' }] }],
    },
  ],
  arrows: [
    { from: 'read-crm', to: 'wait-reply', through: [], maybe: false },
    { from: 'wait-reply', to: 'update-billing', through: [], maybe: false },
  ],
}

const BASE_TRIGGER: ByItself = {
  sort: 'event',
  says: 'When crm.ticket.created arrives',
  on: false,
  problem: null,
  last_problem: null,
  lost: [],
  turned_on_by: null,
  turned_on_at: null,
  next: null,
  address: null,
  can_turn_on: true,
  why_not: null,
  can_turn_off: false,
  source: 'crm',
  event_type: 'crm.ticket.created',
}

const ALERT_OFF: ByItself = {
  ...BASE_TRIGGER,
  sort: 'alert',
  says: 'When an alert fires',
  source: 'alertmanager',
  event_type: null,
  severity: ['critical', 'high'],
}

const workflow = (by_itself: ByItself): Workflow => ({ ...WORKFLOW, by_itself })

let calls: Array<{ path: string; body: unknown }>

beforeEach(() => {
  page.canAct = true
  calls = []
  page.request.mockReset().mockImplementation(async (path: string, init?: { body?: string }) => {
    const body = init?.body ? JSON.parse(init.body) : undefined
    calls.push({ path, body })
    return {}
  })
})

afterEach(cleanup)

describe('PRD-324 W3 map cards', () => {
  it('renders distinct styling, icon label, and Signal badge for wait_for_signal cards', () => {
    const { container } = show(<WorkflowMap picture={W3_PICTURE} />)

    const slot = container.querySelector('[data-kind="wait_for_signal"]')
    expect(slot).not.toBeNull()

    const card = screen.getByRole('article', { name: 'Wait for vendor reply' })
    expect(card.textContent).toContain('Wait for signal')
    expect(card.textContent).toContain('Signal')
    expect(card.className).toContain('border-l-info')
  })

  it('renders Read-only and Write-approval governance badges and account pills on check cards', () => {
    const { container } = show(<WorkflowMap picture={W3_PICTURE} />)

    expect(container.querySelector('[data-scope-tier="read_only"]')).not.toBeNull()
    expect(container.querySelector('[data-scope-tier="write_approved"]')).not.toBeNull()

    const readCard = screen.getByRole('article', { name: 'Lookup customer' })
    const readScope = within(readCard).getByLabelText('Governance scope')
    expect(readScope.textContent).toContain('Read-only')
    expect(within(readScope).getByLabelText('Account: acme-crm')).toBeInTheDocument()

    const writeCard = screen.getByRole('article', { name: 'Issue credit' })
    const writeScope = within(writeCard).getByLabelText('Governance scope')
    expect(writeScope.textContent).toContain('Write-approval')
    expect(within(writeScope).getByLabelText('Account: billing-prod')).toBeInTheDocument()

    const fallbackCard = screen.getByRole('article', { name: 'Tag ticket' })
    const fallbackScope = within(fallbackCard).getByLabelText('Governance scope')
    expect(fallbackScope.textContent).toContain('Write-approval')
    expect(within(fallbackScope).getByLabelText('Account: support-desk')).toBeInTheDocument()

    const standardCard = screen.getByRole('article', { name: 'Post status update' })
    const standardScope = within(standardCard).getByLabelText('Governance scope')
    expect(standardScope.textContent).toContain('Standard')
    expect(standardScope.textContent).not.toContain('Read-only')
    expect(within(standardScope).getByLabelText('Account: slack-ops')).toBeInTheDocument()

    const plainCard = screen.getByRole('article', { name: 'Internal check' })
    expect(within(plainCard).queryByLabelText('Governance scope')).toBeNull()
  })
})

describe('PRD-324 W3 event and alert trigger activation panels', () => {
  it('renders event subscription panel with turn-on and turn-off controls', async () => {
    const first = show(<StartsByItself workflow={workflow(BASE_TRIGGER)} itself={BASE_TRIGGER} />)

    const region = screen.getByRole('region', { name: 'Event trigger subscription' })
    expect(within(region).getByText('Inactive')).toBeInTheDocument()
    expect(within(region).getByText('crm')).toBeInTheDocument()
    expect(within(region).getByText('crm.ticket.created')).toBeInTheDocument()
    expect(screen.queryByText('Send test payload')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Turn on' }))
    await waitFor(() => {
      expect(calls.some((c) => c.path.endsWith('/turn-on'))).toBe(true)
    })

    first.unmount()
    const eventOn: ByItself = {
      ...BASE_TRIGGER,
      on: true,
      turned_on_by: 'Sam',
      turned_on_at: '2026-12-29T10:00:00Z',
      can_turn_on: false,
      can_turn_off: true,
    }
    show(<StartsByItself workflow={workflow(eventOn)} itself={eventOn} />)
    expect(within(screen.getByRole('region', { name: 'Event trigger subscription' })).getByText('Subscribed')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Turn off' }))
    await waitFor(() => {
      expect(calls.some((c) => c.path.endsWith('/turn-off'))).toBe(true)
    })
  })

  it('renders alert trigger panel with deduplicated severity pills, default fallback, and error state', async () => {
    const alertWithDupes: ByItself = { ...ALERT_OFF, severity: ['critical', 'high', 'critical'] }
    const first = show(<StartsByItself workflow={workflow(alertWithDupes)} itself={alertWithDupes} />)

    const region = screen.getByRole('region', { name: 'Alert trigger status' })
    expect(within(region).getByText('In-cluster alert trigger')).toBeInTheDocument()
    expect(within(region).getByText('Inactive')).toBeInTheDocument()
    expect(within(region).getAllByText('critical')).toHaveLength(1)
    expect(within(region).getAllByText('high')).toHaveLength(1)
    expect(within(region).getByText('alertmanager')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Turn on' }))
    await waitFor(() => {
      expect(calls.some((c) => c.path.endsWith('/turn-on'))).toBe(true)
    })

    first.unmount()
    const alertOn: ByItself = {
      ...ALERT_OFF,
      on: true,
      severity: [],
      turned_on_by: 'Alex',
      turned_on_at: '2026-12-29T11:00:00Z',
      can_turn_on: false,
      can_turn_off: true,
    }
    const second = show(<StartsByItself workflow={workflow(alertOn)} itself={alertOn} />)
    const activeRegion = screen.getByRole('region', { name: 'Alert trigger status' })
    expect(within(activeRegion).getByText('Listening')).toBeInTheDocument()
    expect(within(activeRegion).getByText('All severities')).toBeInTheDocument()

    second.unmount()
    const alertErr: ByItself = { ...alertOn, on: false, problem: 'Alert stream disconnected', can_turn_on: true }
    show(<StartsByItself workflow={workflow(alertErr)} itself={alertErr} />)
    expect(within(screen.getByRole('region', { name: 'Alert trigger status' })).getByText('Error')).toBeInTheDocument()
  })
})
