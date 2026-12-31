/** PRD-320 US-402 and US-403: what starts a workflow by itself, on its page and on a run that it started. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'

const page = vi.hoisted(() => ({ request: vi.fn(), canAct: true, at: 'workflow=flow-1' }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }), useSearchParams: () => new URLSearchParams(page.at) }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: page.request, getBaseUrl: () => 'https://api.example.com' } }))
vi.mock('@/components/command-center/use-can-act', () => ({ useCanAct: () => page.canAct }))
vi.mock('@/hooks/use-agent-api', () => ({ useAgents: () => ({ data: [] }) }))
vi.mock('@/lib/theme-host/api', () => ({ useStepUp: <T,>(action: T): T => action }))

import type { ByItself, Workflow } from '@/types/workflows'
import { sayTime, sayWhoStarted } from '../say'
import { WorkflowsTab } from '../workflows-tab'
import { PICTURE, RUN, show, WORKFLOW } from './stand-ins'

const OFF: ByItself = {
  sort: 'schedule', says: 'Every Monday at 09:00, London time', on: false, problem: null, last_problem: null, lost: [], turned_on_by: null, turned_on_at: null,
  next: null, address: null, can_turn_on: true, why_not: null, can_turn_off: false,
}
const ON: ByItself = { ...OFF, on: true, turned_on_by: 'Kim', turned_on_at: '2026-12-25T01:00:00Z', next: '2026-12-28T09:00:00Z', can_turn_on: false, can_turn_off: true }
const CALLED: ByItself = { ...ON, sort: 'webhook', says: 'A signed call from another system', next: null, address: '/api/workflow-calls/start-1' }
const workflow = (by_itself: ByItself | null, more: Partial<Workflow> = {}): Workflow => ({ ...WORKFLOW, by_itself, ...more })
let served: Workflow
let answers: Record<string, () => unknown>

beforeEach(() => {
  page.canAct = true
  page.at = 'workflow=flow-1'
  served = workflow(OFF)
  answers = {}
  page.request.mockReset().mockImplementation(async (path: string) => {
    const found = Object.keys(answers).find((end) => path.endsWith(end))
    if (found) return answers[found]()
    return path.startsWith('/api/workflow-runs') ? { runs: [] } : served
  })
})
afterEach(cleanup)

const sent = (end: string) => page.request.mock.calls.filter(([path]) => String(path).endsWith(end)).length
const section = () => screen.findByRole('region', { name: 'What starts it by itself' })

describe('what starts a workflow by itself', () => {
  it('is turned on by a person, who hears whose name its runs start in', async () => {
    answers['/turn-on'] = () => {
      served = workflow(ON)
      return { id: 'start-1', address: null, secret: null }
    }
    show(<WorkflowsTab />)
    expect((await section()).textContent).toContain('Off. It runs only when a person starts it.')
    expect((await section()).textContent).toContain('Its runs start in your name, so somebody else has to approve what they change.')
    fireEvent.click(screen.getByRole('button', { name: 'Turn on' }))
    expect(await screen.findByText(`On since ${sayTime(ON.turned_on_at!)}, in the name of Kim. The next time is ${sayTime(ON.next!)}.`)).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Turn on' })).toBeNull()
  })

  it('shows the secret of a signed call right after it is turned on, and not later', async () => {
    served = workflow({ ...CALLED, on: false, address: null, can_turn_on: true, can_turn_off: false })
    answers['/turn-on'] = () => {
      served = workflow(CALLED)
      return { id: 'start-1', address: CALLED.address, secret: 'whsec_once' }
    }
    const first = show(<WorkflowsTab />)
    fireEvent.click(await screen.findByRole('button', { name: 'Turn on' }))
    expect(await screen.findByText('whsec_once')).toBeTruthy()
    expect(screen.getByText('https://api.example.com/api/workflow-calls/start-1')).toBeTruthy()
    first.unmount()
    show(<WorkflowsTab />)
    expect(await screen.findByText('https://api.example.com/api/workflow-calls/start-1')).toBeTruthy()
    expect(screen.queryByText('whsec_once')).toBeNull()
  })

  it('is turned off, and says why when that did not work', async () => {
    served = workflow(ON)
    answers['/turn-off'] = () => {
      throw new Error('Nothing starts it by itself, so there is nothing to turn off.')
    }
    show(<WorkflowsTab />)
    fireEvent.click(await screen.findByRole('button', { name: 'Turn off' }))
    expect((await screen.findByRole('alert')).textContent).toBe('Nothing starts it by itself, so there is nothing to turn off.')
  })

  it('asks before it ends the address of a signed call, and ends it only on a yes', async () => {
    served = workflow(CALLED)
    answers['/turn-off'] = () => {
      served = workflow({ ...CALLED, on: false, address: null, can_turn_on: true, can_turn_off: false })
      return { id: 'start-1' }
    }
    show(<WorkflowsTab />)
    fireEvent.click(await screen.findByRole('button', { name: 'Turn off' }))
    const question = await screen.findByRole('alertdialog')
    expect(question.textContent).toContain('stop working at once')
    expect(question.textContent).toContain('a new address and a new secret')
    expect(sent('/turn-off')).toBe(0)

    fireEvent.click(within(question).getByRole('button', { name: 'Keep it on' }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(sent('/turn-off')).toBe(0)

    fireEvent.click(screen.getByRole('button', { name: 'Turn off' }))
    fireEvent.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'Turn off' }))
    await waitFor(() => expect(sent('/turn-off')).toBe(1))
    expect(await screen.findByRole('button', { name: 'Turn on' })).toBeTruthy()
  })

  it.each(['stripe_v1', 'shopify_hmac', 'github_hmac'])('does not promise a new secret where the other system or the person has it (%s)', async (signature_profile) => {
    served = workflow({ ...CALLED, signature_profile })
    show(<WorkflowsTab />)
    fireEvent.click(await screen.findByRole('button', { name: 'Turn off' }))
    const question = await screen.findByRole('alertdialog')
    expect(question.textContent).toContain('a new address. Give it to the other system, and enter the secret here again.')
    expect(question.textContent).not.toContain('new secret')
  })

  it.each(['schedule', 'ticket', 'event', 'alert'] as const)('turns off what a %s starts at one click', async (sort) => {
    served = workflow({ ...ON, sort })
    answers['/turn-off'] = () => ({ id: 'start-1' })
    show(<WorkflowsTab />)
    fireEvent.click(await screen.findByRole('button', { name: 'Turn off' }))
    await waitFor(() => expect(sent('/turn-off')).toBe(1))
    expect(screen.queryByRole('alertdialog')).toBeNull()
  })

  it('says why it starts nothing any more, and why it started nothing the last time', async () => {
    served = workflow({ ...ON, on: false, can_turn_on: true, problem: 'Whoever turned it on has left.' })
    const first = show(<WorkflowsTab />)
    expect((await section()).textContent).toContain('Whoever turned it on has left.')
    expect(screen.getByRole('button', { name: 'Turn on' })).toBeTruthy()
    first.unmount()
    served = workflow({ ...ON, last_problem: { why: 'It started 60 runs in the last hour.', at: '2026-12-25T02:00:00Z' } })
    show(<WorkflowsTab />)
    expect((await section()).textContent).not.toContain('new address')
    expect((await section()).textContent).toContain(`It started nothing at ${sayTime('2026-12-25T02:00:00Z')}: It started 60 runs in the last hour.`)
  })

  it('names each ticket whose run could not start, and says that a signed call gets a new address', async () => {
    served = workflow({ ...ON, lost: [{ why: 'Ticket #0012: There is no Reviewer.', at: '2026-12-25T02:00:00Z' }, { why: 'Ticket #0013: There is no Reviewer.', at: '2026-12-25T03:00:00Z' }] })
    const first = show(<WorkflowsTab />)
    expect((await section()).textContent).toContain('Ticket #0012: There is no Reviewer.')
    expect((await section()).textContent).toContain('Ticket #0013: There is no Reviewer.')
    first.unmount()
    served = workflow({ ...ON, sort: 'webhook', on: false, can_turn_on: true, problem: 'It has to be turned on again.' })
    show(<WorkflowsTab />)
    expect((await section()).textContent).toContain('Turning it on again gives a new address and a new secret. Give the other system both.')
  })

  it('tells someone who may not turn it on why, and a viewer gets no buttons', async () => {
    served = workflow({ ...OFF, can_turn_on: false, why_not: 'Only an owner or admin can let another system start runs.' })
    const first = show(<WorkflowsTab />)
    expect(await screen.findByText('Only an owner or admin can let another system start runs.')).toBeTruthy()
    first.unmount()
    page.canAct = false
    served = workflow(ON)
    show(<WorkflowsTab />)
    await section()
    expect(screen.queryByRole('button', { name: 'Turn off' })).toBeNull()
  })

  it('is not there when only a person starts it, and what it fills in is on the page when it can', async () => {
    served = workflow(null)
    const first = show(<WorkflowsTab />)
    await screen.findByRole('heading', { name: WORKFLOW.title })
    expect(screen.queryByRole('region', { name: 'What starts it by itself' })).toBeNull()
    first.unmount()
    served = workflow(OFF, { picture: { ...PICTURE, head: { ...PICTURE.head, given: [{ label: 'repo', parts: [{ text: 'acme/' }, { fact: "the call's name" }] }] } } })
    show(<WorkflowsTab />)
    expect((await screen.findByText(/Started by itself, it fills in/)).textContent).toBe("Started by itself, it fills in repo: acme/the call's name.")
  })
})

describe('a run that nobody started', () => {
  it.each([
    [{ by: 'schedule', planned: '2026-12-25T09:00:00Z', late: true } as const, `Started by its schedule, for ${sayTime('2026-12-25T09:00:00Z')} and late, in the name of Sam`],
    [{ by: 'ticket', ticket: 7, number: '#0012', column: 'review' } as const, 'Started by ticket #0012, in the name of Sam'],
    [{ by: 'webhook', call: 'msg_1' } as const, 'Started by a signed call from another system, in the name of Sam'],
    [null, 'Started by Sam'],
  ])('says what did', (because, says) => {
    expect(sayWhoStarted({ because, started_by: 'Sam' })).toBe(says)
  })

  it('says it on its page', async () => {
    page.at = 'run=run-1'
    page.request.mockResolvedValue({ ...RUN, because: { by: 'ticket', ticket: 7, number: '#0012', column: 'review' } })
    show(<WorkflowsTab />)
    await waitFor(() => expect(screen.getByText(/Started by ticket #0012, in the name of Sam/)).toBeTruthy())
  })
})
