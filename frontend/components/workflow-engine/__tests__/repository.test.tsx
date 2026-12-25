/** PRD-320 US-404 and US-405: workflows whose files are kept in a repository or came with a module. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react'

const page = vi.hoisted(() => ({ request: vi.fn(), canAct: true, at: '' }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }), useSearchParams: () => new URLSearchParams(page.at) }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: page.request } }))
vi.mock('@/components/command-center/use-can-act', () => ({ useCanAct: () => page.canAct }))
vi.mock('@/hooks/use-agent-api', () => ({ useAgents: () => ({ data: [] }) }))

import type { Loaded, LoadedFile, Workflow } from '@/types/workflows'
import { WorkflowsTab } from '../workflows-tab'
import { show, WORKFLOW } from './stand-ins'

const COMMIT = 'a'.repeat(40)
const WHERE = { repo: 'acme/ops', branch: 'main', folder: 'flows' }
const file = (more: Partial<LoadedFile>): LoadedFile => ({ path: 'flows/one.yaml', name: 'one', result: 'same', version: 1, error: null, line: null, id: null, waits: false, runs: null, ...more })
const looked = (files: LoadedFile[], more: Partial<Loaded> = {}): Loaded => ({ commit: COMMIT, good: true, saved: false, files, ...more })
let kept: { repository: typeof WHERE | null; may: boolean }
let answers: Record<string, unknown>
let served: Workflow

beforeEach(() => {
  Object.assign(page, { canAct: true, at: '' })
  kept = { repository: WHERE, may: true }
  answers = {}
  served = WORKFLOW
  page.request.mockReset().mockImplementation(async (path: string, init?: { method?: string }) => {
    if (path === '/api/workflow-repository' && !init) return kept
    const answer = answers[`${init?.method ?? 'GET'} ${path}`]
    if (answer instanceof Error) throw answer
    if (answer) return answer
    if (path.startsWith('/api/workflow-definitions?')) return { workflows: [], examples: [{ name: 'e', title: 'An example', for: 'x', source: '', agents: [] }], only_looking: null, kept_elsewhere: kept.repository && 'This workspace keeps its workflows in acme/ops.' }
    if (path.startsWith('/api/workflow-definitions/')) return served
    return { runs: [], drafts: [], rules: [], checks: [], may: false }
  })
})
afterEach(cleanup)

const look = async () => fireEvent.click(await screen.findByRole('button', { name: 'See what changed there' }))

describe('workflows that are kept in a repository', () => {
  it('are looked at and then loaded, at the commit that was looked at', async () => {
    answers['POST /api/workflow-repository/look'] = looked([file({ result: 'changed', version: 3 }), file({ path: 'flows/two.yaml', name: 'two', result: 'new' }), file({ path: '', name: 'old', result: 'only here' }), file({ path: 'flows/same.yaml', name: 'same' })])
    answers['POST /api/workflow-repository/load'] = looked([file({ id: 'flow-1', result: 'changed', version: 3, waits: true, runs: 2 }), file({ id: 'flow-2', name: 'two', result: 'new', runs: 1 }), file({ name: 'same' })], { saved: true })
    show(<WorkflowsTab />)
    await look()
    expect(await screen.findByText('flows/one.yaml: version 3 of one')).toBeTruthy()
    expect(screen.getByText('flows/two.yaml: a new workflow, two')).toBeTruthy()
    expect(screen.getByText('old is here and has no file there. It stays as it is')).toBeTruthy()
    expect(screen.queryByText(/same.yaml/)).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Load them' }))
    expect([...(await screen.findByRole('status')).querySelectorAll('p, li')].map((one) => one.textContent)).toEqual([
      'Commit aaaaaaaaaaaa is loaded.',
      'one: version 3 waits until somebody else says that it may run. Version 2 runs until then',
      'two: version 1 runs from now on',
    ])
    expect(page.request).toHaveBeenCalledWith('/api/workflow-repository/load', { method: 'POST', body: JSON.stringify({ commit: COMMIT }) })
  })

  it('are not loaded while one is wrong, and it is named with its line', async () => {
    answers['POST /api/workflow-repository/look'] = looked([file({ result: 'refused', error: 'step rest needs a wait', line: 7 }), file({ path: 'flows/two.yaml', result: 'read' })], { good: false })
    show(<WorkflowsTab />)
    await look()
    expect(await screen.findByText('flows/one.yaml, line 7: step rest needs a wait')).toBeTruthy()
    expect(screen.queryByText(/two.yaml/)).toBeNull()
    expect(screen.queryByRole('button', { name: 'Load them' })).toBeNull()
  })

  it('say when there is nothing to load, and when the branch has moved on', async () => {
    answers['POST /api/workflow-repository/look'] = looked([file({})])
    const first = show(<WorkflowsTab />)
    await look()
    expect(await screen.findByText(/Nothing to load/)).toBeTruthy()
    first.unmount()
    answers['POST /api/workflow-repository/look'] = looked([file({ result: 'new' })])
    answers['POST /api/workflow-repository/load'] = new Error('The branch main has a newer commit now.')
    show(<WorkflowsTab />)
    await look()
    fireEvent.click(await screen.findByRole('button', { name: 'Load them' }))
    expect((await screen.findByRole('alert')).textContent).toBe('The branch main has a newer commit now.')
  })

  it('offer nothing to write here', async () => {
    show(<WorkflowsTab />)
    await screen.findByText(/They are kept in acme\/ops, on the branch main, in the folder flows/)
    expect(screen.queryByRole('button', { name: 'Write its file' })).toBeNull()
    expect(screen.queryByText('An example')).toBeNull()
  })

  it('are put there by somebody who manages the workspace, and nobody else is asked', async () => {
    kept = { repository: null, may: false }
    const first = show(<WorkflowsTab />)
    await screen.findByText('An example')
    expect(screen.queryByRole('region', { name: 'Where the files are kept' })).toBeNull()
    first.unmount()
    kept = { repository: null, may: true }
    answers['PUT /api/workflow-repository'] = { repository: WHERE }
    show(<WorkflowsTab />)
    fireEvent.click(await screen.findByRole('button', { name: 'Keep them in a repository' }))
    fireEvent.change(screen.getByLabelText('Repository on GitHub'), { target: { value: 'acme/ops' } })
    fireEvent.change(screen.getByLabelText(/^Folder/), { target: { value: 'flows' } })
    fireEvent.click(screen.getByRole('button', { name: 'Keep them there' }))
    await waitFor(() => expect(page.request).toHaveBeenCalledWith('/api/workflow-repository', { method: 'PUT', body: JSON.stringify(WHERE) }))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  })
})

describe('the page of a workflow that is kept elsewhere', () => {
  it('says where, and changes nothing here', async () => {
    page.at = 'workflow=flow-1'
    served = { ...WORKFLOW, kept_elsewhere: 'It came with the module acme.release, and only that module changes it.' }
    show(<WorkflowsTab />)
    expect(await screen.findByText('It came with the module acme.release, and only that module changes it.')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Start' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: /Change/ })).toBeNull()
  })

  it('has no Start while its module is off', async () => {
    page.at = 'workflow=flow-1'
    served = { ...WORKFLOW, kept_elsewhere: 'It came with a module.', module_is_off: 'It came with the module acme.release, which is not on here, so it starts no runs.' }
    show(<WorkflowsTab />)
    expect(await screen.findByText(/which is not on here/)).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Start' })).toBeNull()
  })
})
