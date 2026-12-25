/**
 * What the Playbook editor holds: a new Playbook starts empty whatever was edited before it, and an edit saves the
 * inputs as they stand in the form, none included. The editor, its inputs and the save are the real ones; the backend
 * is a stub that holds the digest and keeps the saves it was sent.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { useState } from 'react'

vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))
vi.mock('../playbook-step-builder', () => ({ PlaybookStepBuilder: () => null }))
vi.mock('../playbook-execution-config', () => ({ PlaybookExecutionConfig: () => null }))
vi.mock('../playbook-schedule-config', () => ({ PlaybookScheduleConfig: () => null }))
vi.mock('../playbook-preview-panel', () => ({ PlaybookPreviewPanel: () => null }))
vi.mock('../playbook-step-versions', () => ({ useStepVersions: () => ({ source: undefined, changed: false }) }))

import { CreatePlaybookModal, type PlaybookFormValues } from '../create-playbook-modal'

const ADDRESS = 'weekly-digest-1'
const INPUTS = {
  topic: { type: 'string', description: 'What about', required: true, default: 'news' },
  seats: { type: 'number', description: '', required: false, default: 0 },
}
const DIGEST: PlaybookFormValues = {
  name: 'Weekly digest', description: 'Sums up the week.', inputs: JSON.stringify(INPUTS), outputs: '{}',
  steps: [{ step_id: 's1', order: 1, agent_id: '3', prompt_template: 'Summarise', error_handling: 'stop' }],
  execution_config: {
    mode: 'sequential', max_retries: 3, timeout_per_step: 120000, total_timeout: 600000, auto_learning: true,
    parallel_limit: 5, memory_isolation: 'shared',
  },
  schedule_config: { type: 'cron', cron_expression: '0 9 * * *', trigger_config: {} },
}

const saves: Array<Record<string, unknown>> = []

async function backend(_url: string, init?: RequestInit): Promise<Response> {
  const saved = init?.method === 'PUT'
  if (saved) saves.push(JSON.parse(String(init?.body)))
  const stored = { template_id: ADDRESS, inputs: INPUTS }
  return new Response(JSON.stringify(saved ? { recipe: stored } : stored), {
    status: 200, headers: { 'Content-Type': 'application/json' },
  })
}

type Opened = 'nothing' | 'edit' | 'new'

/** The library's way with the editor: always on the page, opened to edit the digest or to make a new Playbook. */
function Library() {
  const [opened, setOpened] = useState<Opened>('nothing')
  const editing = opened === 'edit'
  return (
    <>
      <button type="button" onClick={() => setOpened('edit')}>edit the digest</button>
      <button type="button" onClick={() => setOpened('new')}>make a new one</button>
      <CreatePlaybookModal
        open={opened !== 'nothing'} onClose={() => setOpened('nothing')}
        initialData={editing ? DIGEST : undefined} recipeId={editing ? ADDRESS : undefined}
      />
    </>
  )
}

function openLibrary() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  render(<QueryClientProvider client={client}><Library /></QueryClientProvider>)
}

/** The page behind an open dialog is hidden from the roles, so its buttons are found by their text. */
const press = (text: string) => fireEvent.click(screen.getByText(text))
const nameField = () => screen.getByLabelText(/Playbook Name/)

async function saveTheEdit() {
  for (let step = 0; step < 3; step++) press('Next')
  await act(async () => { press('Update Playbook') })
  await vi.waitFor(() => expect(saves).toHaveLength(1))
  return saves[0]
}

beforeEach(() => {
  saves.length = 0
  vi.stubGlobal('fetch', vi.fn(backend))
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('a new Playbook', () => {
  it('starts empty after another one was edited', () => {
    openLibrary()
    press('edit the digest')
    expect(nameField()).toHaveValue('Weekly digest')
    expect(screen.getByDisplayValue('topic')).toBeInTheDocument()
    press('Cancel')

    press('make a new one')

    expect(nameField()).toHaveValue('')
    expect(screen.getByLabelText('Description')).toHaveValue('')
    expect(screen.queryByDisplayValue('topic')).toBeNull()
  })
})

describe('the inputs of an edited Playbook', () => {
  it('are saved as none once every one is removed', async () => {
    openLibrary()
    press('edit the digest')
    for (const _ of Object.keys(INPUTS)) fireEvent.click(screen.getAllByRole('button', { name: 'Remove input field' })[0])

    expect((await saveTheEdit()).inputs).toEqual({})
  })

  it('are saved as they were when nothing was changed', async () => {
    openLibrary()
    press('edit the digest')

    expect((await saveTheEdit()).inputs).toEqual(INPUTS)
  })
})
