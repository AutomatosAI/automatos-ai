/**
 * PRD-291 US-103, US-105, US-108 — the Heartbeat tab over the page's real draft registry and a double of
 * apiClient: the part is dirty only after a change, Save sends the drawn fields and no channel_id (D22: the
 * API no longer carries it), a failed load registers nothing and Retry reads again, Run now succeeds or says
 * it failed, and a viewer reads text and changes nothing. §4.9a (US-403): the settings are the main column,
 * Run now and the last result the side, for an editor and a viewer; no side is drawn when it would be empty.
 */
import type { ReactNode } from 'react'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({
  canEdit: true,
  config: undefined as unknown,
  configFails: false,
  last: null as unknown,
  runFails: false,
  runAnswer: undefined as unknown,
  api: { get: vi.fn(), put: vi.fn(), post: vi.fn() },
}))

vi.mock('@/lib/api-client', () => ({ apiClient: world.api }))
vi.mock('next/link', () => ({
  default: ({ href, children }: { href: string; children: ReactNode }) => <a href={href}>{children}</a>,
}))
// Radix's select needs layout jsdom lacks: its items stand in as always-visible options.
vi.mock('@/components/ui/select', async () => {
  const { createContext, useContext } = await import('react')
  const Ctx = createContext<{ value: string; set: (v: string) => void }>({ value: '', set: () => {} })
  return {
    Select: ({ value, onValueChange, children }: { value: string; onValueChange: (v: string) => void; children: ReactNode }) => (
      <Ctx.Provider value={{ value, set: onValueChange }}>{children}</Ctx.Provider>
    ),
    SelectTrigger: () => null,
    SelectValue: () => null,
    SelectContent: ({ children }: { children: ReactNode }) => <div>{children}</div>,
    SelectItem: ({ value, children }: { value: string; children: ReactNode }) => {
      const ctx = useContext(Ctx)
      return <button type="button" role="option" aria-selected={ctx.value === value} onClick={() => ctx.set(value)}>{children}</button>
    },
  }
})
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
// The help icon is a button inside each field's label, which a label query would also find.
vi.mock('@/components/ui/help-tooltip', () => ({ InlineHelp: () => null }))
vi.mock('../../../agent-page-context', () => ({
  useAgentPage: () => ({ agentId: 12, canEdit: world.canEdit }),
}))

import { toast } from 'sonner'

import { useDraft } from '@/components/shared/page/draft/draft-registry'
import { AgentDraftProvider } from '../../../agent-draft'
import HeartbeatTab from '../../heartbeat-tab'

/** The main column's cap when it has no side (`components/shared/page/columns.tsx`). */
const MAIN_ALONE_CAP = 'max-w-[48rem]'

const STORED = {
  enabled: true, interval_minutes: 60, inherit_active_hours: true, active_hours_start: '08:00',
  active_hours_end: '20:00', prompt: 'check mail', auto_act: false, report_to: 'orchestrator',
  webhook_url: '',
}

function Readout() {
  const draft = useDraft()
  return (
    <div>
      <span data-testid="dirty">{String(draft.dirty)}</span>
      <button type="button" onClick={() => { void draft.saveAll() }}>save all</button>
      <button type="button" onClick={draft.discardAll}>discard all</button>
    </div>
  )
}

function renderTab(active = true) {
  return render(<AgentDraftProvider><HeartbeatTab active={active} /><Readout /></AgentDraftProvider>)
}

const prompt = () => screen.getByLabelText('Heartbeat Prompt') as HTMLTextAreaElement
const dirty = () => screen.getByTestId('dirty').textContent

beforeEach(() => {
  world.canEdit = true
  world.config = STORED
  world.configFails = false
  world.last = { status: 'success', created_at: '2026-12-01T10:00:00Z', findings: [{ check: 'llm_analysis', detail: 'All quiet' }] }
  world.runFails = false
  world.runAnswer = { agent_id: 12, status: 'success', findings: [{ check: 'llm_analysis', detail: 'Ran now' }], actions_taken: 0, tokens_used: 9 }
  vi.mocked(toast.success).mockClear()
  vi.spyOn(console, 'error').mockImplementation(() => {})
  world.api.get.mockImplementation(async (path: string) => {
    if (path.endsWith('/config')) {
      if (world.configFails) throw new Error('403')
      return world.config
    }
    if (path.endsWith('/last')) return world.last
    return null
  })
  world.api.put.mockResolvedValue({})
  world.api.post.mockImplementation(async () => {
    if (world.runFails) throw new Error('boom')
    return world.runAnswer
  })
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  Object.values(world.api).forEach((fn) => fn.mockReset())
})

describe('the settings part', () => {
  it('shows the stored settings and the last result, clean until a change', async () => {
    renderTab()
    await waitFor(() => expect(prompt().value).toBe('check mail'))
    expect(await screen.findByText('All quiet')).toBeInTheDocument()
    expect(dirty()).toBe('false')
    fireEvent.change(prompt(), { target: { value: 'check tasks' } })
    await waitFor(() => expect(dirty()).toBe('true'))
  })

  it('shows a stored interval that is not offered as its own choice, clean, and offers no Weekly', async () => {
    world.config = { ...STORED, interval_minutes: 45 }
    renderTab()
    await waitFor(() => expect(prompt().value).toBe('check mail'))
    expect(screen.getByRole('option', { name: 'Every 45 minutes' })).toHaveAttribute('aria-selected', 'true')
    expect(screen.queryByRole('option', { name: 'Weekly' })).toBeNull()
    expect(dirty()).toBe('false')
  })

  it('saves the drawn fields through the config PUT, sends no channel_id even when a read carries one, then is clean', async () => {
    world.config = { ...STORED, channel_id: 'C01ABC' }
    renderTab()
    await waitFor(() => expect(prompt().value).toBe('check mail'))
    fireEvent.change(prompt(), { target: { value: 'check tasks' } })
    await waitFor(() => expect(dirty()).toBe('true'))
    await act(async () => { fireEvent.click(screen.getByText('save all')) })
    expect(world.api.put).toHaveBeenCalledWith('/api/heartbeat/agents/12/config', { ...STORED, prompt: 'check tasks' })
    await waitFor(() => expect(dirty()).toBe('false'))
    expect(screen.queryByLabelText(/channel/i)).toBeNull()
  })

  it('goes back to the loaded settings on discard', async () => {
    renderTab()
    await waitFor(() => expect(prompt().value).toBe('check mail'))
    fireEvent.change(prompt(), { target: { value: 'x' } })
    await waitFor(() => expect(dirty()).toBe('true'))
    fireEvent.click(screen.getByText('discard all'))
    await waitFor(() => expect(prompt().value).toBe('check mail'))
    expect(dirty()).toBe('false')
  })
})

describe('Report to', () => {
  const option = (name: string) => screen.getByRole('option', { name })
  const REPORT_OPTIONS = ['Workspace notifications', 'Auto (assign ticket)', 'Webhook URL']

  it('offers three choices, links the workspace one to its settings, and reads no integrations or channels', async () => {
    renderTab()
    await waitFor(() => expect(prompt().value).toBe('check mail'))
    const names = screen.getAllByRole('option').map((o) => o.textContent ?? '')
    expect(names.filter((n) => REPORT_OPTIONS.includes(n))).toEqual(REPORT_OPTIONS)
    expect(names.some((n) => /slack|telegram|db only/i.test(n))).toBe(false)
    expect(screen.getByRole('link', { name: 'Notification preferences' })).toHaveAttribute('href', '/settings/notifications')
    const paths = world.api.get.mock.calls.map(([path]) => String(path))
    expect(paths.some((path) => path.includes('integrations') || path.includes('/api/channels'))).toBe(false)
  })

  it('shows a stored slack as the workspace choice, clean, and sends it back unchanged', async () => {
    world.config = { ...STORED, report_to: 'slack' }
    renderTab()
    await waitFor(() => expect(prompt().value).toBe('check mail'))
    expect(option('Workspace notifications')).toHaveAttribute('aria-selected', 'true')
    expect(dirty()).toBe('false')
    fireEvent.change(prompt(), { target: { value: 'edited' } })
    await waitFor(() => expect(dirty()).toBe('true'))
    await act(async () => { fireEvent.click(screen.getByText('save all')) })
    expect(world.api.put).toHaveBeenCalledWith(
      '/api/heartbeat/agents/12/config', { ...STORED, report_to: 'slack', prompt: 'edited' },
    )
  })

  it('picking Auto and saving sends auto; picking the workspace choice sends orchestrator', async () => {
    world.config = { ...STORED, report_to: 'slack' }
    renderTab()
    await waitFor(() => expect(prompt().value).toBe('check mail'))
    fireEvent.click(option('Auto (assign ticket)'))
    await waitFor(() => expect(dirty()).toBe('true'))
    await act(async () => { fireEvent.click(screen.getByText('save all')) })
    expect(world.api.put).toHaveBeenLastCalledWith('/api/heartbeat/agents/12/config', { ...STORED, report_to: 'auto' })
    fireEvent.click(option('Workspace notifications'))
    await waitFor(() => expect(dirty()).toBe('true'))
    await act(async () => { fireEvent.click(screen.getByText('save all')) })
    expect(world.api.put).toHaveBeenLastCalledWith('/api/heartbeat/agents/12/config', { ...STORED, report_to: 'orchestrator' })
  })
})

describe('a config that did not load', () => {
  it('says so, draws no fields, registers no part, and Retry reads again', async () => {
    world.configFails = true
    renderTab()
    expect(await screen.findByTestId('heartbeat-load-failed')).toHaveTextContent('did not load')
    expect(screen.queryByLabelText('Heartbeat Prompt')).toBeNull()
    expect(screen.queryByLabelText('Enable Heartbeat')).toBeNull()
    expect(dirty()).toBe('false')
    await act(async () => { fireEvent.click(screen.getByText('Retry')) })
    const reads = () => world.api.get.mock.calls.filter(([path]) => String(path).endsWith('/config')).length
    await waitFor(() => expect(reads()).toBe(2))
    world.configFails = false
    await act(async () => { fireEvent.click(await screen.findByText('Retry')) })
    await waitFor(() => expect(prompt().value).toBe('check mail'))
    expect(world.api.put).not.toHaveBeenCalled()
  })
})

describe('Run now', () => {
  it('posts to the run route and shows the new result', async () => {
    renderTab()
    await screen.findByText('Run Now')
    await screen.findByText('All quiet')
    world.last = { status: 'success', created_at: '2026-12-02T10:00:00Z', findings: [{ check: 'llm_analysis', detail: 'Ran now' }] }
    await act(async () => { fireEvent.click(screen.getByText('Run Now')) })
    expect(world.api.post).toHaveBeenCalledWith('/api/heartbeat/agents/12/run')
    expect(await screen.findByText('Ran now')).toBeInTheDocument()
    expect(screen.queryByText('Unknown time')).toBeNull()
    expect(toast.success).toHaveBeenCalledWith('Heartbeat executed')
  })

  it.each([
    ['is already running', { status: 'skipped', reason: 'already_running' }, 'The heartbeat did not run. It is already running.'],
    ['may not run at all', null, 'The heartbeat did not run.'],
  ])('says a heartbeat that %s did not run, and keeps the last result', async (_case, answer, said) => {
    world.runAnswer = answer
    renderTab()
    await screen.findByText('All quiet')
    await act(async () => { fireEvent.click(screen.getByText('Run Now')) })
    expect(await screen.findByRole('alert')).toHaveTextContent(said)
    expect(toast.success).not.toHaveBeenCalled()
    expect(screen.getByText('All quiet')).toBeInTheDocument()
  })

  it('says a run that ended in an error did, and shows its stored result', async () => {
    world.runAnswer = { status: 'error', findings: [{ check: 'exec_error', detail: 'The model did not answer' }] }
    renderTab()
    await screen.findByText('All quiet')
    world.last = { status: 'error', created_at: '2026-12-02T10:00:00Z', findings: [{ check: 'exec_error', detail: 'The model did not answer' }] }
    await act(async () => { fireEvent.click(screen.getByText('Run Now')) })
    expect(await screen.findByRole('alert')).toHaveTextContent('ended in an error')
    expect(await screen.findByText('The model did not answer')).toBeInTheDocument()
    expect(toast.success).not.toHaveBeenCalled()
  })

  it('says it did not run when the call fails, and says it uses saved settings while unsaved', async () => {
    world.runFails = true
    renderTab()
    await waitFor(() => expect(prompt().value).toBe('check mail'))
    fireEvent.change(prompt(), { target: { value: 'edited' } })
    expect(await screen.findByText(/uses the saved settings/)).toBeInTheDocument()
    await act(async () => { fireEvent.click(screen.getByText('Run Now')) })
    expect(await screen.findByRole('alert')).toHaveTextContent('did not run')
  })
})

// PRD-291 §4.9a, US-403: the settings in the main column (the card), Run now and the last result in the side.
describe('main and side', () => {
  const main = () => screen.getByTestId('tab-main')
  const side = () => screen.getByTestId('tab-side')
  const enableSwitch = () => screen.getByRole('switch', { name: 'Enable Heartbeat' })

  it('an editor: the card and every field in main; Run now and the last result in the side', async () => {
    renderTab()
    await waitFor(() => expect(prompt().value).toBe('check mail'))
    expect(within(main()).getByTestId('heartbeat-editor')).toBeInTheDocument()
    expect(within(main()).getByText('Agent Heartbeat')).toBeInTheDocument()
    for (const label of ['Enable Heartbeat', 'Heartbeat Prompt', 'Auto-Act on Findings']) {
      expect(within(main()).getByLabelText(label)).toBeInTheDocument()
    }
    for (const label of ['Interval', 'Active Hours', 'Report To']) {
      expect(within(main()).getByText(label)).toBeInTheDocument()
    }
    expect(within(main()).getByRole('option', { name: 'Auto (assign ticket)' })).toBeInTheDocument()
    expect(within(main()).getByTestId('heartbeat-report-help')).toBeInTheDocument()
    expect(within(side()).getByText('Run Now')).toBeInTheDocument()
    expect(await within(side()).findByTestId('heartbeat-last-result')).toHaveTextContent('All quiet')
    expect(within(main()).queryByText('Run Now')).toBeNull()
    expect(within(main()).queryByTestId('heartbeat-last-result')).toBeNull()
  })

  it('a viewer: the read view in main, the last result in the side, and no Run now', async () => {
    world.canEdit = false
    renderTab()
    expect(await within(await screen.findByTestId('tab-main')).findByTestId('heartbeat-read-view')).toHaveTextContent('check mail')
    expect(within(side()).getByTestId('heartbeat-last-result')).toHaveTextContent('All quiet')
    expect(screen.queryByText('Run Now')).toBeNull()
  })

  it('a viewer of a heartbeat that never ran: the columns with the card alone, held to a card width, no side', async () => {
    world.canEdit = false
    world.last = null
    renderTab()
    const readView = await screen.findByTestId('heartbeat-read-view')
    await waitFor(() => expect(world.api.get).toHaveBeenCalledWith('/api/heartbeat/agents/12/last'))
    expect(screen.getByTestId('tab-columns')).toContainElement(main())
    expect(main()).toContainElement(readView)
    expect(main()).toHaveClass(MAIN_ALONE_CAP)
    expect(screen.queryByTestId('tab-side')).toBeNull()
  })

  it('off and never run: no side; turning it on puts Run now in the side, beside the same card, keeping focus', async () => {
    world.config = { ...STORED, enabled: false }
    world.last = null
    renderTab()
    const editor = await screen.findByTestId('heartbeat-editor')
    expect(main()).toContainElement(editor)
    expect(main()).toHaveClass(MAIN_ALONE_CAP)
    expect(screen.queryByTestId('tab-side')).toBeNull()
    expect(screen.queryByText('Run Now')).toBeNull()
    const toggle = enableSwitch()
    toggle.focus()
    fireEvent.click(toggle)
    expect(within(await screen.findByTestId('tab-side')).getByText('Run Now')).toBeInTheDocument()
    expect(within(main()).getByLabelText('Heartbeat Prompt')).toBeInTheDocument()
    expect(screen.getByTestId('heartbeat-editor')).toBe(editor)
    expect(enableSwitch()).toBe(toggle)
    expect(toggle).toHaveFocus()
    expect(main()).not.toHaveClass(MAIN_ALONE_CAP)
    expect(dirty()).toBe('true')
    fireEvent.click(toggle)
    await waitFor(() => expect(screen.queryByTestId('tab-side')).toBeNull())
    expect(enableSwitch()).toBe(toggle)
    expect(toggle).toHaveFocus()
  })

  it('loading and a failed read are drawn once, in the card, with no side', async () => {
    world.configFails = true
    renderTab()
    expect(screen.getAllByText('Loading heartbeat settings')).toHaveLength(1)
    expect(screen.getByTestId('tab-main')).toHaveClass(MAIN_ALONE_CAP)
    expect(screen.queryByTestId('tab-side')).toBeNull()
    expect(await screen.findAllByTestId('heartbeat-load-failed')).toHaveLength(1)
    expect(screen.getByText('Agent Heartbeat')).toBeInTheDocument()
    expect(screen.queryByTestId('tab-side')).toBeNull()
  })
})

describe('a viewer', () => {
  it('reads the settings and the last result as text, with no field, Run now or part', async () => {
    world.canEdit = false
    renderTab()
    expect(await screen.findByTestId('heartbeat-read-view')).toHaveTextContent('check mail')
    expect(await screen.findByText('All quiet')).toBeInTheDocument()
    expect(screen.queryByLabelText('Heartbeat Prompt')).toBeNull()
    expect(screen.queryByText('Run Now')).toBeNull()
    expect(dirty()).toBe('false')
    expect(world.api.put).not.toHaveBeenCalled()
    expect(world.api.post).not.toHaveBeenCalled()
  })
})
