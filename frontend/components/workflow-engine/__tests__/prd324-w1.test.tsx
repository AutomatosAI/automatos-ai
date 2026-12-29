/** PRD-324 Wave 1 (US-104): transform/repeat map cards, repeat attempt progress & history, and what-if transform preview. */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, within } from '@testing-library/react'

const state = vi.hoisted(() => ({
  run: undefined as unknown,
  path: undefined as unknown,
}))

vi.mock('@/hooks/use-workflows-api', () => ({
  useWorkflowRun: () => ({ data: state.run, isLoading: false, error: null, refetch: vi.fn() }),
  useTakeBack: () => ({ mutate: vi.fn(), isLoading: false, isError: false, error: null }),
  useControlRun: () => ({ mutate: vi.fn(), isLoading: false, isError: false, error: null }),
  useAnswerCard: () => ({ mutate: vi.fn(), isLoading: false, isError: false, error: null }),
  useNameStandIn: () => ({ mutate: vi.fn(), isLoading: false, isError: false, error: null }),
  useCasePath: () => ({ data: state.path, isError: false, error: null }),
}))

import { WorkflowMap } from '@/components/workflow-map/workflow-map'
import { RunView } from '../run-view'
import { PictureWithCases } from '../what-if'
import type { CasePath, Picture, WorkflowRun } from '@/types/workflows'
import { ROW, show } from './stand-ins'

const W1_PICTURE: Picture = {
  head: {
    title: 'Order triage',
    name: 'order-triage',
    about: [{ text: 'Order ' }, { fact: 'order_id' }],
    starts: 'A webhook starts it',
    given: [],
    facts: [{ name: 'order_id', label: 'order id', kind: 'text', says: 'text' }],
  },
  cards: [
    {
      id: 'shape-order',
      kind: 'transform',
      title: 'Compute totals',
      after: [],
      changes: false,
      unapproved: false,
      place: { row: 0, column: 0 },
      lines: [{ sort: 'gives', parts: [{ text: 'grand total, item count' }] }],
    },
    {
      id: 'fix-and-verify',
      kind: 'repeat',
      title: 'Fix failing checks',
      after: ['shape-order'],
      changes: false,
      unapproved: false,
      place: { row: 1, column: 0 },
      lines: [{ sort: 'rule', parts: [{ text: 'Up to 3 attempts' }] }],
    },
  ],
  arrows: [{ from: 'shape-order', to: 'fix-and-verify', through: [], maybe: false }],
}

afterEach(() => {
  cleanup()
  state.run = undefined
  state.path = undefined
})

describe('PRD-324 W1 map cards', () => {
  it('renders distinct styling, labels, and badges for transform and repeat cards', () => {
    const { container } = show(<WorkflowMap picture={W1_PICTURE} />)

    const transformSlot = container.querySelector('[data-kind="transform"]')
    const repeatSlot = container.querySelector('[data-kind="repeat"]')
    expect(transformSlot).not.toBeNull()
    expect(repeatSlot).not.toBeNull()

    const transformCard = screen.getByRole('article', { name: 'Compute totals' })
    expect(transformCard.textContent).toContain('Transform')
    expect(transformCard.textContent).toContain('Deterministic')
    expect(transformCard.className).toContain('border-l-info')

    const repeatCard = screen.getByRole('article', { name: 'Fix failing checks' })
    expect(repeatCard.textContent).toContain('Repeat loop')
    expect(repeatCard.textContent).toContain('Retry loop')
    expect(repeatCard.className).toContain('border-l-warning')
  })
})

describe('PRD-324 W1 RunView repeat progress and transform output', () => {
  it('shows live attempt progress badge, collapsible attempt history, and formatted transform output', () => {
    const run: WorkflowRun = {
      ...ROW,
      latest_version: 1,
      mission_id: null,
      started_by: 'Sam',
      because: null,
      picture: W1_PICTURE,
      facts: [{ label: 'order id', value: 'ORD-42' }],
      steps: {
        'shape-order': {
          state: 'done',
          ended: '2026-12-25T01:02:00Z',
          by: null,
          found: [],
          outputs: { grand_total: 129.5, item_count: 3, is_high_value: false },
          items: null,
          tickets: [],
          approvals: [],
        },
        'fix-and-verify': {
          state: 'working',
          began: '2026-12-25T01:03:00Z',
          by: null,
          attempt: 2,
          max_attempts: 3,
          attempts: [
            {
              attempt: 1,
              state: 'failed',
              error: 'Unit tests failed on checkout_spec',
              steps: [{ id: 'run-tests', title: 'Run tests', state: 'failed', error: 'AssertionError' }],
            },
            {
              attempt: 2,
              state: 'working',
            },
          ],
          found: [],
          items: null,
          tickets: [],
          approvals: [],
        },
      },
      cards: [],
      changed: [],
      people: [],
      paused_because: null,
    }
    state.run = run

    show(<RunView id="run-1" />)

    // Transform output preview
    const preview = screen.getByLabelText('Transform output')
    expect(preview.textContent).toContain('"grand_total": 129.5')
    expect(preview.textContent).toContain('"item_count": 3')

    // Repeat attempt progress badge
    expect(screen.getByText('Attempt 2 / 3')).toBeInTheDocument()

    // Collapsible attempt history (folded while working)
    const summary = screen.getByText('Attempt history (2)')
    const details = summary.closest('details')
    expect(details).not.toBeNull()
    expect(details).not.toHaveAttribute('open')

    const list = within(screen.getByRole('list', { name: 'Attempt history' }))
    expect(list.getByText('Unit tests failed on checkout_spec')).toBeInTheDocument()
    expect(list.getByText(/Run tests/)).toBeInTheDocument()
  })

  it('defensively reads attempt history from step.answer.attempts and opens details when failed', () => {
    const run: WorkflowRun = {
      ...ROW,
      state: 'failed',
      latest_version: 1,
      mission_id: null,
      started_by: 'Sam',
      because: null,
      picture: W1_PICTURE,
      facts: [],
      steps: {
        'shape-order': {
          state: 'done',
          by: null,
          found: [{ label: 'subtotal', value: 42 }],
          items: null,
          tickets: [],
          approvals: [],
        },
        'fix-and-verify': {
          state: 'failed',
          error: 'Max attempts exhausted',
          by: null,
          answer: {
            max_attempts: 2,
            attempts: [
              { attempt: 1, state: 'failed', error: 'lint failed' },
              { attempt: 2, state: 'failed', error: 'tests failed' },
            ],
          },
          found: [],
          items: null,
          tickets: [],
          approvals: [],
        },
      },
      cards: [],
      changed: [],
      people: [],
      paused_because: null,
    }
    state.run = run

    show(<RunView id="run-1" />)

    expect(screen.getByText('Attempt 2 / 2')).toBeInTheDocument()
    const details = screen.getByText('Attempt history (2)').closest('details')
    expect(details).toHaveAttribute('open')
    expect(screen.getByLabelText('Transform output').textContent).toContain('"subtotal": 42')
  })
})

describe('PRD-324 W1 what-if transform preview', () => {
  it('displays deterministic transform outputs returned by /path simulation', () => {
    const path: CasePath = {
      ran: ['shape-order', 'fix-and-verify'],
      questions: [],
      transforms: {
        'shape-order': { grand_total: 612.75, is_high_value: true },
      },
    }
    state.path = path

    show(<PictureWithCases source="name: order-triage" picture={W1_PICTURE} />)
    fireEvent.click(screen.getByRole('button', { name: 'What if…' }))

    const section = screen.getByLabelText('Transform preview')
    expect(within(section).getByText('Compute totals')).toBeInTheDocument()
    expect(within(section).getByLabelText('Compute totals output').textContent).toContain('"grand_total": 612.75')
    expect(within(section).getByLabelText('Compute totals output').textContent).toContain('"is_high_value": true')
  })

  it('supports alternate outputs key and omits preview when none returned', () => {
    state.path = {
      ran: ['shape-order'],
      questions: [],
      outputs: { 'shape-order': { item_count: 5 } },
    } satisfies CasePath

    const { rerender } = show(<PictureWithCases source="name: order-triage" picture={W1_PICTURE} />)
    fireEvent.click(screen.getByRole('button', { name: 'What if…' }))
    expect(screen.getByLabelText('Compute totals output').textContent).toContain('"item_count": 5')

    state.path = { ran: ['shape-order'], questions: [] } satisfies CasePath
    rerender(<PictureWithCases source="name: order-triage" picture={W1_PICTURE} />)
    expect(screen.queryByLabelText('Transform preview')).toBeNull()
  })
})
