/**
 * PRD-319 US-109: a Playbook asks for what it needs. The Classic library's Run opens a form drawn from the
 * Playbook's declared inputs and sends them as `input_data`; a Playbook with none runs on the click, as before.
 * The Studio dialog's use of the same form is in assignments/__tests__/run-playbook-dialog.test.tsx.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

const server = vi.hoisted(() => ({
  playbooks: [] as Array<Record<string, unknown>>,
  runs: [] as unknown[],
}))

vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }) }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: {} }) }))
vi.mock('@/hooks/use-agent-api', () => ({ useAgents: () => ({ data: [] }) }))
vi.mock('@/hooks/use-playbook-api', () => ({
  useWorkflowPlaybooks: () => ({ data: { items: server.playbooks }, isLoading: false, error: null, refetch: vi.fn() }),
  useRecordPlaybookUsage: () => ({ mutateAsync: vi.fn() }),
  useExecutePlaybook: () => ({
    mutateAsync: async (variables: unknown) => {
      server.runs.push(variables)
      return { recipe_execution_id: 'exec-1' }
    },
  }),
  usePlaybookExecutions: () => ({ data: { items: [] } }),
}))
vi.mock('@/components/workflows/playbook-dialogs', () => ({ PlaybookDialogs: () => null }))
vi.mock('@/components/workflows/playbook-run-dots', () => ({ PlaybookRunDots: () => null }))

import { PlaybooksTab } from '@/components/workflows/playbooks-tab'
import { declaredRunInputs, missingRunInputs, runInputData } from '../playbook-run-inputs'

const playbook = (inputs: unknown) => ({
  id: 10, template_id: 'welcome', name: 'Welcome', description: '', inputs,
  steps: [{ step_id: 's1', order: 1, prompt_template: 'Welcome {{cafe}}', agent_id: 1 }],
})

function library(inputs: unknown) {
  server.playbooks = [playbook(inputs)]
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(<QueryClientProvider client={client}><PlaybooksTab viewMode="grid" /></QueryClientProvider>)
  fireEvent.click(screen.getByRole('button', { name: /run/i }))
}

beforeEach(() => { server.runs = [] })
afterEach(cleanup)

describe('the declared inputs, read as the server reads them', () => {
  it('reads text stored as JSON, a sentence, true/false and the three types', () => {
    const stored = JSON.stringify({
      cafe: 'The café', sure: true, seats: { type: 'number', default: 12 }, vip: { type: 'boolean', default: 'true' },
    })

    expect(declaredRunInputs(stored)).toEqual([
      { name: 'cafe', kind: 'text', required: false, description: 'The café', initial: '' },
      { name: 'sure', kind: 'text', required: true, description: '', initial: '' },
      { name: 'seats', kind: 'number', required: false, description: '', initial: '12' },
      { name: 'vip', kind: 'boolean', required: false, description: '', initial: true },
    ])
    expect(declaredRunInputs('not json')).toEqual([])
    expect(declaredRunInputs(null)).toEqual([])
  })

  it('sends a number as a number, yes/no as true/false, and leaves a blank one out', () => {
    const fields = declaredRunInputs({ seats: { type: 'number' }, vip: { type: 'boolean' }, note: { type: 'string' } })

    expect(runInputData(fields, { seats: '4', vip: false, note: '  ' })).toEqual({ seats: 4, vip: false })
  })

  it('leaves out a yes/no nobody chose that has no default, and counts a required one as missing', () => {
    const fields = declaredRunInputs({ vip: { type: 'boolean', required: true }, news: { type: 'boolean' } })

    expect(runInputData(fields, {})).toEqual({})
    expect(missingRunInputs(fields, {})).toEqual(['vip'])
    expect(missingRunInputs(fields, { vip: false })).toEqual([])
  })
})

describe('Run in the Classic library', () => {
  it('asks for a declared input, names a required one left empty, and sends what was typed', async () => {
    library({ cafe: { type: 'string', required: true, description: 'The café' } })

    expect(server.runs).toEqual([])
    fireEvent.click(screen.getByRole('button', { name: 'Run now' }))
    expect(screen.getByText('cafe is required.')).toBeInTheDocument()
    expect(server.runs).toEqual([])

    fireEvent.change(screen.getByRole('textbox', { name: /cafe/ }), { target: { value: 'Blue Door' } })
    fireEvent.click(screen.getByRole('button', { name: 'Run now' }))

    await waitFor(() => expect(server.runs).toEqual([{ playbookId: 'welcome', inputData: { cafe: 'Blue Door' } }]))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  })

  it('shows a yes/no with no default as not chosen yet, and takes No for an answer', async () => {
    library({ vip: { type: 'boolean', required: true } })

    expect(screen.getByRole('radio', { name: 'Yes' })).not.toBeChecked()
    expect(screen.getByRole('radio', { name: 'No' })).not.toBeChecked()
    fireEvent.click(screen.getByRole('button', { name: 'Run now' }))
    expect(screen.getByText('vip is required.')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('radio', { name: 'No' }))
    fireEvent.click(screen.getByRole('button', { name: 'Run now' }))

    await waitFor(() => expect(server.runs).toEqual([{ playbookId: 'welcome', inputData: { vip: false } }]))
  })

  it('runs a Playbook with no inputs on the click, with no dialog', async () => {
    library({})

    await waitFor(() => expect(server.runs).toEqual([{ playbookId: 'welcome' }]))
    expect(screen.queryByRole('dialog')).toBeNull()
  })
})
