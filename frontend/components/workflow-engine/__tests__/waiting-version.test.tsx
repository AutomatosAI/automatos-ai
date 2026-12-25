/** PRD-320 US-307: a version that waits for a second person's yes, as each of them sees it. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react'

const page = vi.hoisted(() => ({ request: vi.fn(), canAct: true }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }), useSearchParams: () => new URLSearchParams('workflow=flow-1') }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: page.request } }))
vi.mock('@/components/command-center/use-can-act', () => ({ useCanAct: () => page.canAct }))
vi.mock('@/hooks/use-agent-api', () => ({ useAgents: () => ({ data: [] }) }))

import type { WaitingVersion, Workflow } from '@/types/workflows'
import { WorkflowChatCard } from '../chat-card'
import { WorkflowsTab } from '../workflows-tab'
import { DRAFT, show, WORKFLOW } from './stand-ins'

const [FIRST] = WORKFLOW.versions
const WAITING: WaitingVersion = { since: 1, changes: DRAFT.changes, warnings: DRAFT.warnings, written_by: 'Sam', may: true, why_not: null, alone: false, said_yes: null }
const workflow = (waiting: Partial<WaitingVersion> = {}, more: Partial<Workflow> = {}): Workflow => ({
  ...WORKFLOW, version: 2, latest_version: 2, waiting: { ...WAITING, ...waiting },
  versions: [{ ...FIRST, version: 2, waits: true, let_run_by: null, let_run_at: null }, FIRST], ...more,
})
let served: Workflow
const LET_RUN = '/api/workflow-definitions/flow-1/versions/2/let-run'

beforeEach(() => {
  page.canAct = true
  served = workflow()
  page.request.mockReset().mockImplementation(async (path: string) => {
    if (path === LET_RUN) {
      served = WORKFLOW
      return { id: 'flow-1', version: 2 }
    }
    return path.startsWith('/api/workflow-runs') ? { runs: [] } : served
  })
})
afterEach(cleanup)

describe('a version that waits for a yes', () => {
  it('shows what it changes and asks for less, and is let run by a second person', async () => {
    show(<WorkflowsTab />)
    const waits = await screen.findByRole('region', { name: 'Version 2 waits for a yes' })
    expect(waits.textContent).toContain('Sam wrote it. Someone else has to say that it may run. Until then, version 1 runs.')
    expect(waits.textContent).toContain('needs one yes fewer')
    expect(waits.textContent).toContain('What it changes in version 1')
    fireEvent.click(screen.getByRole('button', { name: 'Let version 2 run' }))
    await waitFor(() => expect(screen.queryByRole('region', { name: 'Version 2 waits for a yes' })).toBeNull())
    expect(page.request).toHaveBeenCalledWith(LET_RUN, expect.objectContaining({ method: 'POST' }))
  })

  it('tells the person who wrote it that someone else has to', async () => {
    served = workflow({ may: false, why_not: 'You wrote this version, so someone else has to say that it may run' })
    show(<WorkflowsTab />)
    expect(await screen.findByText('You wrote this version, so someone else has to say that it may run.')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Let version 2 run' })).toBeNull()
  })

  it('tells someone who is alone here that the record shows it', async () => {
    served = workflow({ alone: true })
    show(<WorkflowsTab />)
    expect(await screen.findByText(/The record shows that you did it alone/)).toBeTruthy()
    expect(screen.queryByText(/Someone else has to say/)).toBeNull()
  })

  it('says who said yes when that was not enough', async () => {
    served = workflow({ written_by: 'Sam and Kim', said_yes: 'Kim' })
    show(<WorkflowsTab />)
    const waits = await screen.findByRole('region', { name: 'Version 2 waits for a yes' })
    expect(waits.textContent).toContain('Sam and Kim wrote it. Kim said yes. Someone else has to as well.')
  })

  it("asks for the facts of the version that runs, on the page and on Auto's card", async () => {
    const facts = [...WORKFLOW.picture.head.facts, { name: 'day', label: 'day', kind: 'text' as const, says: 'text' }]
    served = workflow({}, { picture: { ...WORKFLOW.picture, head: { ...WORKFLOW.picture.head, facts } } })
    show(<WorkflowChatCard card={{ kind: 'start', id: 'flow-1', facts: {} }} />)
    expect(await screen.findByText('This runs version 1. Version 2 is not used yet: it waits for a yes.')).toBeTruthy()
    expect(screen.getByLabelText('repo')).toBeTruthy()
    expect(screen.queryByLabelText('day')).toBeNull()
  })

  it('has no Start while nothing may run', async () => {
    served = workflow({ since: null, changes: [], warnings: [] }, { runs_version: null })
    show(<WorkflowsTab />)
    expect(await screen.findByText(/Until then, nothing runs/)).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Start' })).toBeNull()
  })

  it('starts the version that may run, and says that a newer one waits', async () => {
    show(<WorkflowsTab />)
    fireEvent.click(await screen.findByRole('button', { name: 'Start' }))
    expect((await screen.findByRole('dialog')).textContent).toContain('It runs version 1 to its end, also if a newer version is saved meanwhile. Version 2 is not used yet: it waits for a yes.')
  })

  it("is said on Auto's card for a start", async () => {
    served = workflow({}, { runs_version: null })
    show(<WorkflowChatCard card={{ kind: 'start', id: 'flow-1', facts: {} }} />)
    expect(await screen.findByText(/It cannot run yet/)).toBeTruthy()
  })
})
