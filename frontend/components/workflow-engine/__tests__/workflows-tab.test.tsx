/** PRD-320 US-107: the list, one workflow, and a run, as a person uses them. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'

const page = vi.hoisted(() => ({ search: '', push: vi.fn(), request: vi.fn(), canAct: true }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: page.push, replace: page.push }), useSearchParams: () => new URLSearchParams(page.search) }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: page.request } }))
vi.mock('@/components/command-center/use-can-act', () => ({ useCanAct: () => page.canAct }))
vi.mock('@/hooks/use-agent-api', () => ({ useAgents: () => ({ data: [{ id: 1, name: 'Mary: the reviewer' }] }) }))

import { WorkflowsTab } from '../workflows-tab'
import { CARD, PICTURE, ROW, RUN, show, WORKFLOW } from './stand-ins'

const EXAMPLE = { name: 'change-to-live', title: 'Take a change live', for: 'From a pull request to live', source: 'steps:\n  - agent: Reviewer\n', agents: ['Reviewer'] }
let answers: Record<string, unknown>
/** What was sent to a path, as an object. */
const sent = (path: string) => page.request.mock.calls.filter(([asked, how]) => asked === path && how?.method === 'POST').map(([, how]) => JSON.parse(how.body))

beforeEach(() => {
  page.search = ''
  page.canAct = true
  answers = {
    '/api/workflow-definitions?archived=false': { workflows: [], examples: [EXAMPLE], only_looking: null, kept_elsewhere: null },
    '/api/workflow-runs?state=open': { runs: [] },
    '/api/workflow-definitions/flow-1': WORKFLOW,
    '/api/workflow-definitions/picture': { picture: PICTURE, problem: null },
    '/api/workflow-runs/run-1': RUN,
  }
  page.request.mockReset().mockImplementation(async (path: string) => {
    if (!(path in answers)) throw new Error(`No answer for ${path}`)
    if (answers[path] instanceof Error) throw answers[path]
    // A change to the run is what the next read of it gives.
    if (path.startsWith('/api/workflow-runs/run-1/')) answers['/api/workflow-runs/run-1'] = answers[path]
    return answers[path]
  })
  page.push.mockReset()
})
afterEach(cleanup)

describe('the list', () => {
  it('starts from an example, with an agent of this workspace in it', async () => {
    answers['/api/workflow-definitions'] = { id: 'flow-1', version: 1 }
    show(<WorkflowsTab />)
    fireEvent.click(await screen.findByRole('button', { name: /From a pull request to live/ }))
    fireEvent.change(screen.getByLabelText(/Who does the work of/), { target: { value: 'Mary: the reviewer' } })
    expect((screen.getByLabelText("The workflow's file") as HTMLTextAreaElement).value).toContain('agent: "Mary: the reviewer"')
    const save = screen.getByRole('button', { name: 'Save' })
    await waitFor(() => expect((save as HTMLButtonElement).disabled).toBe(false))
    fireEvent.click(save)
    await waitFor(() => expect(page.push).toHaveBeenCalledWith('/assignments?tab=workflows&workflow=flow-1'))
  })

  it('says what each open run waits for, and that nobody can end a wait', async () => {
    answers['/api/workflow-runs?state=open'] = { runs: [{ ...ROW, stuck: true, waits: ROW.waits.map((wait) => ({ ...wait, stuck: true })) }] }
    show(<WorkflowsTab />)
    const row = await screen.findByRole('link', { name: /acme\/shop#12/ })
    expect(row.textContent).toContain('Approve the change: Waiting for a yes from an owner or admin')
    expect(row.textContent).toContain('Nobody here can end this wait as things are.')
    expect(row.getAttribute('href')).toBe('/assignments?tab=workflows&run=run-1')
  })

  it('gives a viewer nothing to make', async () => {
    page.canAct = false
    show(<WorkflowsTab />)
    await screen.findByText('No workflows yet')
    expect(screen.queryAllByRole('button')).toEqual([])
  })

  it('says before anything is written that this reader can only look', async () => {
    answers['/api/workflow-definitions?archived=false'] = { workflows: [], examples: [], only_looking: 'Pair this browser.', kept_elsewhere: null }
    show(<WorkflowsTab />)
    expect((await screen.findByRole('note')).textContent).toBe('You can look, but not save, start or approve. Pair this browser.')
  })

  it('says so when it cannot be loaded', async () => {
    answers['/api/workflow-definitions?archived=false'] = new Error('The server is away')
    show(<WorkflowsTab />)
    expect((await screen.findByRole('alert')).textContent).toContain('The server is away')
  })
})

describe('one workflow', () => {
  beforeEach(() => { page.search = 'tab=workflows&workflow=flow-1' })

  it('starts a run with values of the right kind', async () => {
    answers['/api/workflow-definitions/flow-1/runs'] = ROW
    show(<WorkflowsTab />)
    fireEvent.click(await screen.findByRole('button', { name: 'Start' }))
    const form = within(screen.getByRole('dialog'))
    const go = form.getByRole('button', { name: 'Start' }) as HTMLButtonElement
    expect(go.disabled).toBe(true)
    fireEvent.change(form.getByLabelText('repo'), { target: { value: 'acme/shop' } })
    fireEvent.change(form.getByLabelText('pull'), { target: { value: '12' } })
    fireEvent.click(go)
    await waitFor(() => expect(page.push).toHaveBeenCalledWith('/assignments?tab=workflows&run=run-1'))
    expect(sent('/api/workflow-definitions/flow-1/runs')).toEqual([{ facts: { repo: 'acme/shop', pull: 12 } }])
  })

  it('shows each step with what it comes after, in order', async () => {
    show(<WorkflowsTab />)
    const cards = await screen.findAllByRole('article')
    expect(cards.map((card) => card.getAttribute('aria-label'))).toEqual(['Review the change', 'Approve the change', 'Merge it'])
    expect(cards[2].textContent).toContain('After “Approve the change”')
  })
})

describe('a run', () => {
  beforeEach(() => { page.search = 'tab=workflows&run=run-1' })

  it('asks for exactly what a yes allows, and sends the yes', async () => {
    answers['/api/workflow-runs/run-1/cards/7/answer'] = { ...RUN, cards: [] }
    show(<WorkflowsTab />)
    const asked = within(await screen.findByRole('region', { name: 'Approve the change' }))
    expect(asked.getByText(/A yes allows exactly this, for 1 day:/)).toBeTruthy()
    expect(asked.getByText('Merge pull request 12 in acme/shop')).toBeTruthy()
    expect(asked.getByText('Review the change, by Reviewer')).toBeTruthy()
    fireEvent.change(asked.getByLabelText('A note, if you want to leave one'), { target: { value: 'Read it twice' } })
    fireEvent.click(asked.getByRole('button', { name: 'Approve' }))
    await waitFor(() => expect(screen.queryByRole('region', { name: 'Approve the change' })).toBeNull())
    expect(sent('/api/workflow-runs/run-1/cards/7/answer')).toEqual([{ answer: 'yes', values: {}, reason: 'Read it twice' }])
    await waitFor(() => expect(screen.getByRole('status').textContent).toBe('Your approval is saved'))
  })

  it('says how many people still have to answer, and why a paused run is paused', async () => {
    answers['/api/workflow-runs/run-1'] = { ...RUN, state: 'paused', paused_because: 'The spending limit was reached', cards: [{ ...CARD, still_needed: 2 }] }
    show(<WorkflowsTab />)
    expect((await screen.findByRole('region', { name: 'Approve the change' })).textContent).toContain('2 people still have to answer')
    expect(screen.getByText('The spending limit was reached')).toBeTruthy()
  })

  it('asks somebody whose approval ran out whether they had already done it', async () => {
    const ask = { ...CARD, sort: 'ask' as const, covers: [], says: 'Switch the till on', gone: 'Approve the change does not hold any more' }
    answers['/api/workflow-runs/run-1'] = { ...RUN, cards: [ask] }
    show(<WorkflowsTab />)
    expect(await screen.findByText(/does not hold any more, so do not start this now. Was it already done\?/)).toBeTruthy()
    expect(screen.queryByText(/The other system did not say/)).toBeNull()
  })

  it('shows what a person will do in the words of the file, beside the values', async () => {
    const covers = [{ says: 'Release it', does: 'Put [build: version] live', inputs: [{ label: 'build: version', value: '2' }] }]
    answers['/api/workflow-runs/run-1'] = { ...RUN, cards: [{ ...CARD, covers }] }
    show(<WorkflowsTab />)
    const change = (await screen.findByText('Put [build: version] live')).closest('li')
    expect(change?.textContent).toBe('Release itPut [build: version] livebuild: version:2')
  })

  it.each([['stopped', true], ['failed', true], ['finished', false]] as const)('names what a %s run left outside: %s', async (state, names) => {
    answers['/api/workflow-runs/run-1'] = { ...RUN, state, ended_at: '2026-12-25T02:00:00Z', outcome: 'It is over', cards: [], changed: ['Release it. Nobody knows yet whether this happened'] }
    show(<WorkflowsTab />)
    await screen.findByText(/It is over/)
    expect(screen.queryByText('Release it. Nobody knows yet whether this happened') !== null).toBe(names)
  })

  it('says that the engine could not move a run, and not that nobody can end the wait', async () => {
    const waits = [{ step: '', title: 'The engine', why: 'This run could not be moved', since: '2026-12-25T01:05:00Z', stuck: true }]
    answers['/api/workflow-runs/run-1'] = { ...RUN, waits, stuck: true, cards: [] }
    show(<WorkflowsTab />)
    expect((await screen.findByRole('alert')).textContent).toContain('This run could not be moved')
    expect(screen.queryByText(/Nobody here can end this wait/)).toBeNull()
  })

  it('says who took a yes back', async () => {
    const yes = { card: 7, by: 'Sam', at: '2026-12-25T01:06:00Z', for: 'an editor', reason: null, can_take_back: false, taken_back: { by: 'Ada', at: '2026-12-25T01:07:00Z' } }
    answers['/api/workflow-runs/run-1'] = { ...RUN, steps: { ...RUN.steps, approve: { ...RUN.steps.approve, approvals: [yes] } } }
    show(<WorkflowsTab />)
    expect(await screen.findByText(/Taken back by Ada/)).toBeTruthy()
  })

  it('lets a keyboard reach a long value, and does not stop at each short one', async () => {
    const found = [{ label: 'findings', value: 'Reads well. '.repeat(60) }, { label: 'risk', value: 'low' }]
    answers['/api/workflow-runs/run-1'] = { ...RUN, steps: { ...RUN.steps, review: { ...RUN.steps.review, found } } }
    show(<WorkflowsTab />)
    expect((await screen.findByRole('region', { name: 'findings' })).tabIndex).toBe(0)
    expect(screen.queryByRole('region', { name: 'risk' })).toBeNull()
  })

  it('tells someone who may not answer who can, with no button', async () => {
    answers['/api/workflow-runs/run-1'] = { ...RUN, cards: [{ ...CARD, yours: false, why_not: 'This is for an owner or admin.' }] }
    show(<WorkflowsTab />)
    const asked = within(await screen.findByRole('region', { name: 'Approve the change' }))
    expect(asked.getByText('This is for an owner or admin.')).toBeTruthy()
    expect(asked.queryAllByRole('button')).toEqual([])
  })

  it('takes what a person has to enter for their step', async () => {
    const work = { ...CARD, sort: 'work' as const, covers: [], does: 'Order a laptop', gives: [{ name: 'cost', label: 'cost', kind: 'number' as const, says: 'a number' }] }
    answers['/api/workflow-runs/run-1'] = { ...RUN, cards: [work] }
    answers['/api/workflow-runs/run-1/cards/7/answer'] = RUN
    show(<WorkflowsTab />)
    const done = (await screen.findByRole('button', { name: 'I have done it' })) as HTMLButtonElement
    expect(done.disabled).toBe(true)
    fireEvent.change(screen.getByLabelText('cost'), { target: { value: '900' } })
    fireEvent.click(done)
    await waitFor(() => expect(sent('/api/workflow-runs/run-1/cards/7/answer')).toEqual([{ answer: 'done', values: { cost: 900 } }]))
  })

  it('says how each step stands', async () => {
    show(<WorkflowsTab />)
    const cards = await screen.findAllByRole('article')
    expect(cards.map((card) => card.getAttribute('aria-label'))).toEqual([
      'Review the change: Done', 'Approve the change: Waiting', 'Merge it: Not reached yet'])
  })

  it('says what a stop does not undo before it stops', async () => {
    answers['/api/workflow-runs/run-1'] = { ...RUN, changed: ['Merge pull request 12 in acme/shop'] }
    answers['/api/workflow-runs/run-1/stop'] = { ...RUN, state: 'stopped', ended_at: '2026-12-25T02:00:00Z', outcome: 'Stopped by Sam', cards: [] }
    show(<WorkflowsTab />)
    fireEvent.click(await screen.findByRole('button', { name: 'Stop' }))
    const asked = within(screen.getByRole('dialog'))
    expect(asked.getByRole('listitem').textContent).toBe('Merge pull request 12 in acme/shop')
    expect(sent('/api/workflow-runs/run-1/stop')).toEqual([])
    fireEvent.click(asked.getByRole('button', { name: 'Stop it' }))
    expect(await screen.findByText(/Stopped by Sam/)).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Stop' })).toBeNull()
  })

  it('shows the server\u2019s own words when an answer is refused', async () => {
    answers['/api/workflow-runs/run-1/cards/7/answer'] = new Error('Only a person can do this.')
    show(<WorkflowsTab />)
    fireEvent.click(await screen.findByRole('button', { name: 'Approve' }))
    expect((await screen.findByRole('alert')).textContent).toBe('Only a person can do this.')
  })
})
