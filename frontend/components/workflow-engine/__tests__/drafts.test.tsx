/** PRD-320 US-201, US-202, US-204, US-205, US-206 and US-208: a proposed change, "What if", an edit on the picture, and the card in chat. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'

const page = vi.hoisted(() => ({ search: '', push: vi.fn(), request: vi.fn(), canAct: true }))
const edition = vi.hoisted(() => ({ isEnterprise: false }))
vi.mock('@/lib/edition-name', async (original) => ({ ...(await original<object>()), get isEnterprise() { return edition.isEnterprise } }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: page.push, replace: page.push }), useSearchParams: () => new URLSearchParams(page.search) }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: page.request } }))
vi.mock('@/components/command-center/use-can-act', () => ({ useCanAct: () => page.canAct }))

import type { Draft } from '@/types/workflows'
import { WorkflowChatCard } from '../chat-card'
import { typedOf, read } from '../fact-form'
import { WorkflowsTab } from '../workflows-tab'
import { DRAFT, PICTURE, ROW, show, WORKFLOW } from './stand-ins'

const PATH = '/api/workflow-definitions/path'
let answers: Record<string, unknown>
const sent = (path: string) => page.request.mock.calls.filter(([asked, how]) => asked === path && how?.method === 'POST').map(([, how]) => JSON.parse(how.body))
const given = (more: Partial<Draft>) => { answers['/api/workflow-drafts/draft-1'] = { ...DRAFT, ...more } }

beforeEach(() => {
  page.search = 'draft=draft-1'
  page.canAct = true
  answers = {
    '/api/workflow-definitions?archived=false': { workflows: [], examples: [], only_looking: null, kept_elsewhere: null },
    '/api/workflow-runs?state=open': { runs: [] },
    '/api/workflow-runs?state=open&workflow=flow-1': { runs: [] },
    '/api/workflow-runs?state=ended&workflow=flow-1': { runs: [] },
    '/api/workflow-drafts': { drafts: [DRAFT] },
    '/api/workflow-drafts/draft-1': DRAFT,
    '/api/workflow-definitions/flow-1': WORKFLOW,
  }
  page.request.mockReset().mockImplementation(async (path: string) => {
    if (!(path in answers)) throw new Error(`No answer for ${path}`)
    if (answers[path] instanceof Error) throw answers[path]
    return answers[path]
  })
  page.push.mockReset()
})
afterEach(cleanup)

describe('a draft', () => {
  it('says what asks for less before what changes, and marks the picture', async () => {
    show(<WorkflowsTab />)
    const warning = await screen.findByRole('region', { name: 'Look at this first' })
    expect(warning.textContent).toContain('“Merge it” needs one yes fewer')
    const changes = screen.getByRole('list', { name: 'What changes' })
    expect(warning.compareDocumentPosition(changes) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(changes.textContent).toContain('Before: 2 people')
    const card = screen.getByRole('article', { name: 'Approve the change: Changed' })
    expect(card.querySelector('del')?.textContent).toBe('2 people')
    expect(card.textContent).toContain('Now: 1 person')
    expect(screen.getByRole('article', { name: 'Check it twice: Removed' })).toBeTruthy()
    expect(screen.getByRole('article', { name: 'Merge it' })).toBeTruthy()
  })

  it('says how it starts, on its page and in the chat, because its steps do not', async () => {
    const head = { ...PICTURE.head, starts: 'Every weekday at 08:00, London time', given: [{ label: 'day', parts: [{ fact: 'when it was due' }] }] }
    answers['/api/workflow-drafts/draft-1'] = { ...DRAFT, picture: { ...DRAFT.picture, head } }
    const page = show(<WorkflowsTab />)
    expect(await screen.findByText('Every weekday at 08:00, London time')).toBeTruthy()
    page.unmount()
    show(<WorkflowChatCard card={{ kind: 'draft', id: 'draft-1' }} />)
    const card = await screen.findByRole('region', { name: 'Workflow: Take a change live' })
    expect(card.textContent).toContain('How it starts: Every weekday at 08:00, London timeStarted by itself, it fills in day: when it was due.')
  })

  it('is saved by a click and opens the workflow', async () => {
    answers['/api/workflow-drafts/draft-1/save'] = { id: 'flow-1', version: 2 }
    show(<WorkflowsTab />)
    fireEvent.click(await screen.findByRole('button', { name: 'Save as version 2' }))
    await waitFor(() => expect(page.push).toHaveBeenCalledWith('/assignments?tab=workflows&workflow=flow-1'))
  })

  it('is thrown away only after a second click', async () => {
    answers['/api/workflow-drafts/draft-1/throw-away'] = DRAFT
    show(<WorkflowsTab />)
    fireEvent.click(await screen.findByRole('button', { name: 'Throw away' }))
    expect(sent('/api/workflow-drafts/draft-1/throw-away')).toHaveLength(0)
    fireEvent.click(screen.getByRole('button', { name: 'Yes, throw it away' }))
    await waitFor(() => expect(sent('/api/workflow-drafts/draft-1/throw-away')).toHaveLength(1))
  })

  it.each([
    [{ out_of_date: 3 }, 'Version 3 was saved after this was made', ['Throw away']],
    [{ closed: 'It was thrown away.', state: 'thrown_away' as const }, 'It was thrown away.', []],
  ])('that cannot be saved says why and has no Save', async (more, says, left) => {
    given(more)
    show(<WorkflowsTab />)
    expect((await screen.findByText(new RegExp(says))).textContent).toBeTruthy()
    expect(screen.queryAllByRole('button', { name: /^(Save|Throw|Change)/ }).map((one) => one.textContent)).toEqual(left)
  })

  it('gives a viewer nothing to click', async () => {
    page.canAct = false
    show(<WorkflowsTab />)
    await screen.findByText('Someone who may change workflows can save it.')
    expect(screen.queryByRole('button', { name: /^(Save|Throw|Change)/ })).toBeNull()
  })

  it('shows in the list until someone has looked at it', async () => {
    page.search = ''
    show(<WorkflowsTab />)
    const row = within(await screen.findByRole('list', { name: 'Waiting to be saved' })).getByRole('link')
    expect(row.textContent).toContain('A change to “Take a change live”: One yes is enough')
    expect(row.getAttribute('href')).toBe('/assignments?tab=workflows&draft=draft-1')
  })
})

describe('the picture', () => {
  beforeEach(() => { page.search = 'workflow=flow-1' })

  it('answers what if with the steps that run, and starts nothing', async () => {
    const question = { path: 'review.risk', label: 'risk of “Review the change”', values: [{ value: 'low', says: 'low' }, { value: 'high', says: 'high' }] }
    page.request.mockImplementation(async (path: string, how?: { body: string }) => {
      if (path !== PATH) return answers[path]
      const risk = JSON.parse(how!.body).given['review.risk'] ?? 'low'
      return { ran: risk === 'high' ? ['review', 'approve', 'merge'] : ['review', 'merge'], questions: [{ ...question, taken: risk }] }
    })
    show(<WorkflowsTab />)
    fireEvent.click(await screen.findByRole('button', { name: 'What if…' }))
    await screen.findByText('Then these are skipped: “Approve the change”.')
    expect(screen.getByRole('article', { name: 'Approve the change: Skipped' })).toBeTruthy()
    fireEvent.change(screen.getByLabelText('risk of “Review the change”'), { target: { value: '1' } })
    await screen.findByText('Then every step runs.')
    expect(sent('/api/workflow-definitions/flow-1/runs')).toHaveLength(0)
  })

  it('changes only the values that were touched, and opens what it changes', async () => {
    answers['/api/workflow-definitions/flow-1'] = { ...WORKFLOW, edits: { approve: [
      { path: ['steps', 1, 'title'], label: 'Title', kind: 'title', value: 'Approve the change' },
      { path: ['steps', 1, 'approval', 0, 'count'], label: 'How many people', kind: 'number', value: 2 },
      { path: ['steps', 1, 'approval', 0, 'from', 0], label: 'Who may say yes', kind: 'who', value: 'role:admin' },
      { path: ['steps', 1, 'valid_for'], label: 'How long a yes counts', kind: 'length', value: '4h' },
    ] } }
    answers['/api/workflow-drafts'] = DRAFT
    show(<WorkflowsTab />)
    fireEvent.click(await screen.findByRole('button', { name: 'Change “Approve the change”' }))
    const form = within(await screen.findByRole('dialog'))
    const go = form.getByRole('button', { name: 'See what changes' }) as HTMLButtonElement
    expect(go.disabled).toBe(true)
    fireEvent.change(form.getByLabelText('How many people'), { target: { value: '1' } })
    fireEvent.change(form.getByLabelText('Of what'), { target: { value: 'd' } })
    fireEvent.change(form.getByLabelText('Who may say yes'), { target: { value: 'person:' } })
    fireEvent.change(form.getByLabelText('Their email'), { target: { value: 'sam@example.com' } })
    fireEvent.click(go)
    await waitFor(() => expect(page.push).toHaveBeenCalledWith('/assignments?tab=workflows&draft=draft-1'))
    expect(sent('/api/workflow-drafts')).toEqual([{ workflow: 'flow-1', based_on: 1, edits: [
      { path: ['steps', 1, 'approval', 0, 'count'], value: 1 },
      { path: ['steps', 1, 'approval', 0, 'from', 0], value: 'person:sam@example.com' },
      { path: ['steps', 1, 'valid_for'], value: '4d' },
    ] }])
  })

  it.each([[true, true], [false, false]])('offers a group only where people sign in through their organisation (%s)', async (enterprise, offered) => {
    edition.isEnterprise = enterprise
    answers['/api/workflow-definitions/flow-1'] = { ...WORKFLOW, edits: { approve: [
      { path: ['steps', 1, 'approval', 0, 'from', 0], label: 'Who may say yes', kind: 'who', value: 'role:admin' },
    ] } }
    answers['/api/workflow-drafts'] = DRAFT
    show(<WorkflowsTab />)
    fireEvent.click(await screen.findByRole('button', { name: 'Change “Approve the change”' }))
    const form = within(await screen.findByRole('dialog'))
    expect(form.queryByRole('option', { name: 'A group of your organisation' }) !== null).toBe(offered)
    if (!offered) return
    fireEvent.change(form.getByLabelText('Who may say yes'), { target: { value: 'group:' } })
    expect((form.getByRole('button', { name: 'See what changes' }) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.change(form.getByLabelText('Its name'), { target: { value: 'Release managers' } })
    fireEvent.click(form.getByRole('button', { name: 'See what changes' }))
    await waitFor(() => expect(sent('/api/workflow-drafts')[0].edits).toEqual([{ path: ['steps', 1, 'approval', 0, 'from', 0], value: 'group:Release managers' }]))
  })

  it('of an older version cannot be changed', async () => {
    answers['/api/workflow-definitions/flow-1'] = { ...WORKFLOW, latest_version: 2 }
    show(<WorkflowsTab />)
    await screen.findByRole('button', { name: 'What if…' })
    expect(screen.queryByRole('button', { name: /^Change/ })).toBeNull()
  })
})

describe('the card in chat', () => {
  it('shows the warning and the changes, and saves only on a click', async () => {
    answers['/api/workflow-drafts/draft-1/save'] = { id: 'flow-1', version: 2 }
    show(<WorkflowChatCard card={{ kind: 'draft', id: 'draft-1' }} />)
    await screen.findByText('“Merge it” needs one yes fewer')
    expect(screen.getByRole('link', { name: 'Open' }).getAttribute('href')).toBe('/assignments?tab=workflows&draft=draft-1')
    expect(sent('/api/workflow-drafts/draft-1/save')).toHaveLength(0)
    given({ closed: 'It was saved as version 2.', state: 'saved', saved_version: 2, warnings: [], changes: [] })
    fireEvent.click(screen.getByRole('button', { name: 'Save as version 2' }))
    await screen.findByText(/It was saved as version 2/)
    expect(screen.getByRole('link', { name: 'Open it' }).getAttribute('href')).toBe('/assignments?tab=workflows&workflow=flow-1')
  })

  it('fills in what Auto knew and starts on a click', async () => {
    answers['/api/workflow-definitions/flow-1/runs'] = ROW
    show(<WorkflowChatCard card={{ kind: 'start', id: 'flow-1', facts: { pull: 12 } }} />)
    expect((await screen.findByLabelText('pull') as HTMLInputElement).value).toBe('12')
    expect((screen.getByRole('button', { name: 'Start' }) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.change(screen.getByLabelText('repo'), { target: { value: 'acme/shop' } })
    fireEvent.click(screen.getByRole('button', { name: 'Start' }))
    await screen.findByText(/Started for acme\/shop#12/)
    expect(sent('/api/workflow-definitions/flow-1/runs')).toEqual([{ facts: { repo: 'acme/shop', pull: 12 } }])
  })

  it('shows what a removed step did, and opens a new workflow on its picture', async () => {
    const { unmount } = show(<WorkflowChatCard card={{ kind: 'draft', id: 'draft-1' }} />)
    expect((await screen.findByText('Check it twice')).closest('li')!.textContent).toContain('It said: Looks again')
    expect(screen.getByText('This asks for less than before')).toBeTruthy()
    unmount()
    given({ definition_id: null, based_on: null, changes: [], warnings: ['“Merge it” changes something outside, and nobody has to approve it'] })
    show(<WorkflowChatCard card={{ kind: 'draft', id: 'draft-1' }} />)
    await screen.findByText(/nobody has to approve it/)
    expect(screen.queryByText('This asks for less than before')).toBeNull()
    expect(screen.getByRole('button', { name: 'Hide the picture' })).toBeTruthy()
  })

  it.each([
    ['open', { repo: 'acme/shop' }, ROW, 'Started for acme/shop#12. Follow it'],
    ['ended', { repo: 'acme/shop', pull: 12 }, { ...ROW, ended_at: '2026-12-25T02:00:00Z', state: 'finished' as const }, 'Ended for acme/shop#12. Look at it'],
  ])('says that a run is there already (%s), and starts another only on purpose', async (state, facts, row, says) => {
    answers[`/api/workflow-runs?state=${state}&workflow=flow-1`] = { runs: [row] }
    show(<WorkflowChatCard card={{ kind: 'start', id: 'flow-1', facts }} />)
    expect((await screen.findByRole('list', { name: 'Started before' })).textContent).toBe(says)
    expect(screen.queryByRole('button', { name: 'Start' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Start another' }))
    expect(screen.getByRole('button', { name: 'Start' })).toBeTruthy()
  })

  it('knows a fact by its name, which is not always what the picture calls it', async () => {
    const [repo, pull] = PICTURE.head.facts
    const picture = { ...PICTURE, head: { ...PICTURE.head, about: [{ fact: 'pull number' }], facts: [repo, { ...pull, name: 'pull-number', label: 'pull number' }] } }
    answers['/api/workflow-definitions/flow-1'] = { ...WORKFLOW, picture, runs_head: picture.head }
    answers['/api/workflow-runs?state=ended&workflow=flow-1'] = { runs: [{ ...ROW, about: '13', ended_at: '2026-12-25T03:00:00Z' }, { ...ROW, about: '12', ended_at: '2026-12-25T02:00:00Z' }] }
    show(<WorkflowChatCard card={{ kind: 'start', id: 'flow-1', facts: { 'pull-number': 12 } }} />)
    expect((await screen.findByRole('list', { name: 'Started before' })).textContent).toBe('Ended for 12. Look at it')
  })

  it('does not stop at an ended run about something else', async () => {
    answers['/api/workflow-runs?state=ended&workflow=flow-1'] = { runs: [{ ...ROW, about: 'acme/shop#11', ended_at: '2026-12-25T02:00:00Z' }] }
    show(<WorkflowChatCard card={{ kind: 'start', id: 'flow-1', facts: { repo: 'acme/shop', pull: 12 } }} />)
    expect(await screen.findByRole('button', { name: 'Start' })).toBeTruthy()
  })

  it('says so when it is not there any more', async () => {
    answers['/api/workflow-drafts/draft-1'] = new Error('There is no such draft.')
    show(<WorkflowChatCard card={{ kind: 'draft', id: 'draft-1' }} />)
    expect((await screen.findByRole('alert')).textContent).toBe('There is no such draft.')
  })
})

it.each([['text', 'a'], ['number', 1.5], ['yes/no', false], [{ one_of: [1, 2] }, 2], [{ list_of: 'text' }, ['a', 'b']], ['time', '2030-06-01T09:00:00.000Z']] as const)(
  'a value of the kind %j is the same after its field', (kind, value) => {
    expect(read(typedOf(value, kind as never), kind as never, 'It')).toEqual(value)
  })
