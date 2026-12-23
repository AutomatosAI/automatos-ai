/**
 * PRD-293 §4.5, §4.6, §4.7, §4.10, D24, D30, US-413 — the folded "Advanced" card under the open section:
 *
 * - only the operator gets it, and only for a section the register gives Advanced rows;
 * - folded shut, it says how many settings it holds and reads nothing until opened; it opens itself when the
 *   address names one of its rows, and whenever a search result names one while the section is already open;
 * - it draws the open section's rows the register marks advanced, each with its source, Reset on a row set here,
 *   and the lock with its reason;
 * - Save sends the edited rows only, each set here, including the shown value chosen on a row from the
 *   environment, and keeps what was typed while it was out; a secret is never prefilled and saves on its own;
 * - an operator who only reads the workspace sees the rows as text; a failed read is the failed state with Retry
 *   inside the card; a refused read draws no card; leaving with an edit asks first.
 */
import type { ReactElement } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  read: vi.fn(), bulk: vi.fn(), reset: vi.fn(), saveSecret: vi.fn(), removeSecret: vi.fn(),
}))
const world = vi.hoisted(() => ({ role: 'owner', push: vi.fn() }))

vi.mock('@/lib/api/system-settings', () => ({
  getSettingsByCategory: api.read,
  bulkUpdateSettings: api.bulk,
  resetSetting: api.reset,
  saveSecret: api.saveSecret,
  removeSecret: api.removeSecret,
}))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: world.push, replace: vi.fn() }),
  usePathname: () => '/settings/limits',
}))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ workspace: { id: 'ws-1', role: world.role } }),
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

import type { SystemSetting } from '@/lib/api/system-settings'

import { announceHash } from '../../use-address-hash'
import { ADVANCED_CARD_TEST_ID, ADVANCED_LEAVE_DIALOG_TEST_ID, ADVANCED_SAVE_BAR_TEST_ID, AdvancedCard } from '../advanced-card'

function row(overrides: Partial<SystemSetting>): SystemSetting {
  return {
    id: 0, category: '', key: '', value: '', value_type: 'number', description: null, is_sensitive: false,
    is_required: false, default_value: null, validation_rules: null, created_at: '', updated_at: '', created_by: 'system',
    section: 'limits', label: null, help: null, source: 'default', locked: false, set_at: null, set_by_name: null, ...overrides,
  }
}

const TURNS = row({
  id: 11, category: 'recipe', key: 'default_max_iterations', value: '20', default_value: '20',
  label: 'Tool turns per Playbook step', help: 'How many tool turns one Playbook step gets.',
})
const MISSION_ALERT = row({
  id: 12, category: 'llm_cost_audit', key: 'mission_budget_alert_usd', value: '5', default_value: '10', source: 'environment',
  label: 'Warn when one Mission spends more than', validation_rules: { options: ['5', '10'] },
})
const TURN_COST = row({
  id: 13, category: 'model_policy', key: 'turn_cost_ceiling_usd', value: '1', default_value: '2', source: 'here',
  label: 'Spend for one chat turn', set_at: '2026-10-12T09:00:00Z', set_by_name: 'An operator',
})
const DAILY = row({ id: 14, category: 'llm_cost_audit', key: 'spend_ceiling_usd', value: '20', label: 'Daily spend limit' })
const OTHER_SECTION = row({ id: 15, category: 'chatbot', key: 'max_tool_iterations', section: 'auto', label: 'Tool turns per message' })

function readOf(turns: SystemSetting = TURNS) {
  return [
    { category: 'chatbot', settings: [OTHER_SECTION], total_count: 1 },
    { category: 'llm_cost_audit', settings: [MISSION_ALERT, DAILY], total_count: 2 },
    { category: 'model_policy', settings: [TURN_COST], total_count: 1 },
    { category: 'recipe', settings: [turns], total_count: 1 },
  ]
}

function show(ui: ReactElement) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
    logger: { log: () => {}, warn: () => {}, error: () => {} },
  })
  return render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>)
}

const header = () => screen.getByRole('button', { name: /^Advanced/ })
const drawnRows = () => screen.getAllByTestId('advanced-row').map((found) => found.getAttribute('data-setting'))

async function openLimits(turns: SystemSetting = TURNS) {
  api.read.mockResolvedValue(readOf(turns))
  show(<AdvancedCard section="limits" isOperator />)
  fireEvent.click(header())
  await screen.findAllByTestId('advanced-row')
}

function saveBar() {
  return screen.getByTestId(ADVANCED_SAVE_BAR_TEST_ID)
}

beforeEach(() => {
  window.localStorage.clear()
  Object.values(api).forEach((fn) => fn.mockReset())
  world.role = 'owner'
  world.push.mockReset()
  api.bulk.mockResolvedValue({ message: 'ok', settings: [] })
  api.reset.mockResolvedValue({ message: 'ok', settings: [] })
  api.saveSecret.mockResolvedValue(undefined)
  window.history.replaceState(null, '', '/settings/limits')
})
afterEach(cleanup)

describe('who gets the card', () => {
  it('draws no card for a section the register gives no Advanced row, nor for anyone but the operator', () => {
    const { unmount } = show(<AdvancedCard section="about" isOperator />)
    expect(screen.queryByTestId(ADVANCED_CARD_TEST_ID)).toBeNull()
    unmount()

    show(<AdvancedCard section="limits" isOperator={false} />)
    expect(screen.queryByTestId(ADVANCED_CARD_TEST_ID)).toBeNull()
    expect(api.read).not.toHaveBeenCalled()
  })

  it('draws no card when the read is refused to this person', async () => {
    api.read.mockRejectedValue(Object.assign(new Error('Admin access required'), { status: 403 }))
    show(<AdvancedCard section="limits" isOperator />)
    fireEvent.click(header())

    await waitFor(() => expect(screen.queryByTestId(ADVANCED_CARD_TEST_ID)).toBeNull())
  })
})

describe('folded shut until opened', () => {
  it('says how many settings it holds, and reads nothing until opened', async () => {
    api.read.mockResolvedValue(readOf())
    show(<AdvancedCard section="limits" isOperator />)

    expect(header()).toHaveAttribute('aria-expanded', 'false')
    expect(screen.getByTestId('card-summary')).toHaveTextContent('4 settings most installs never change')
    expect(api.read).not.toHaveBeenCalled()

    fireEvent.click(header())
    await screen.findAllByTestId('advanced-row')
    expect(api.read).toHaveBeenCalledTimes(1)
  })

  it('comes back open when it was left open, each section with its own memory (PRD-315 1.10)', async () => {
    api.read.mockResolvedValue(readOf())
    const { unmount } = show(<AdvancedCard section="limits" isOperator />)
    fireEvent.click(header())
    await screen.findAllByTestId('advanced-row')
    unmount()

    const other = show(<AdvancedCard section="auto" isOperator />)
    expect(header()).toHaveAttribute('aria-expanded', 'false')
    other.unmount()

    show(<AdvancedCard section="limits" isOperator />)
    expect(header()).toHaveAttribute('aria-expanded', 'true')
    expect(await screen.findAllByTestId('advanced-row')).not.toHaveLength(0)
  })

  it("draws the section's rows the register marks advanced, and no other", async () => {
    await openLimits()

    expect(drawnRows()).toEqual([
      'llm_cost_audit.mission_budget_alert_usd', 'model_policy.turn_cost_ceiling_usd', 'recipe.default_max_iterations',
    ])
    expect(screen.queryByText('Daily spend limit')).toBeNull()
    expect(screen.queryByText('Tool turns per message')).toBeNull()
    expect(document.getElementById('setting-recipe.default_max_iterations')).not.toBeNull()
  })

  it('opens itself when the address names one of its rows', async () => {
    window.history.replaceState(null, '', '/settings/limits#setting-recipe.default_max_iterations')
    api.read.mockResolvedValue(readOf())
    show(<AdvancedCard section="limits" isOperator />)

    expect(header()).toHaveAttribute('aria-expanded', 'true')
    await screen.findAllByTestId('advanced-row')
    expect(api.read).toHaveBeenCalledTimes(1)
  })

  it('opens itself when a search result names one of its rows while the section is already open', async () => {
    api.read.mockResolvedValue(readOf())
    show(<AdvancedCard section="limits" isOperator />)
    expect(header()).toHaveAttribute('aria-expanded', 'false')

    act(() => announceHash('/settings/limits#setting-api_rate_limiting.requests_per_minute'))
    expect(header()).toHaveAttribute('aria-expanded', 'false')
    expect(api.read).not.toHaveBeenCalled()

    act(() => announceHash('/settings/limits#setting-recipe.default_max_iterations'))
    expect(header()).toHaveAttribute('aria-expanded', 'true')
    await screen.findAllByTestId('advanced-row')
    expect(document.getElementById('setting-recipe.default_max_iterations')).not.toBeNull()
  })

  it('opens again for the same result after the person folded it', async () => {
    api.read.mockResolvedValue(readOf())
    show(<AdvancedCard section="limits" isOperator />)
    act(() => announceHash('/settings/limits#setting-recipe.default_max_iterations'))
    await screen.findAllByTestId('advanced-row')

    fireEvent.click(header())
    expect(header()).toHaveAttribute('aria-expanded', 'false')
    act(() => announceHash('/settings/limits#setting-recipe.default_max_iterations'))
    expect(header()).toHaveAttribute('aria-expanded', 'true')
  })
})

describe('each row', () => {
  it('shows where its value comes from, and Reset on a row set here, which reads again', async () => {
    await openLimits()

    const turnCost = within(document.getElementById('setting-model_policy.turn_cost_ceiling_usd') as HTMLElement)
    expect(turnCost.getByTestId('source-chip-set_here')).toBeInTheDocument()
    expect(within(document.getElementById('setting-llm_cost_audit.mission_budget_alert_usd') as HTMLElement)
      .getByTestId('source-chip-environment')).toBeInTheDocument()
    expect(within(document.getElementById('setting-recipe.default_max_iterations') as HTMLElement)
      .queryByRole('button', { name: /^Reset/ })).toBeNull()

    fireEvent.click(turnCost.getByRole('button', { name: 'Reset Spend for one chat turn' }))
    await waitFor(() => expect(api.reset).toHaveBeenCalledWith('model_policy', 'turn_cost_ceiling_usd'))
    await waitFor(() => expect(api.read).toHaveBeenCalledTimes(2))
  })

  it('a locked row shows why, and its control cannot be used', async () => {
    await openLimits({ ...TURNS, locked: true, source: 'environment' })

    const turns = within(document.getElementById('setting-recipe.default_max_iterations') as HTMLElement)
    expect(turns.getByText('Set by the environment. Locked for this install.')).toBeInTheDocument()
    expect(turns.getByLabelText('Tool turns per Playbook step')).toBeDisabled()
    expect(turns.queryByRole('button', { name: /^Reset/ })).toBeNull()
  })

  it('an operator who only reads the workspace sees the values as text, who can change them, and no Save', async () => {
    world.role = 'viewer'
    await openLimits()

    const card = screen.getByTestId(ADVANCED_CARD_TEST_ID)
    expect(within(card).queryAllByRole('spinbutton')).toEqual([])
    expect(within(card).queryAllByRole('combobox')).toEqual([])
    expect(within(card).getAllByText('Only the operator, as an owner or admin of this workspace, can change it.')).toHaveLength(3)
    expect(within(card).queryByRole('button', { name: /^Reset/ })).toBeNull()
  })
})

describe('Save', () => {
  it('sends the edited row only, set here, and reads again', async () => {
    await openLimits()
    expect(screen.queryByTestId(ADVANCED_SAVE_BAR_TEST_ID)).toBeNull()

    fireEvent.change(screen.getByLabelText('Tool turns per Playbook step'), { target: { value: '25' } })
    fireEvent.click(within(saveBar()).getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(api.bulk).toHaveBeenCalledWith([{ id: 11, value: '25', set_here: true }]))
    expect(api.bulk).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(api.read).toHaveBeenCalledTimes(2))
  })

  it('keeps what the person typed while the save was out, unsaved: the save clears only what it sent', async () => {
    await openLimits()
    let land: (value: unknown) => void = () => {}
    api.bulk.mockImplementation(() => new Promise((resolve) => { land = resolve }))
    const valueOf = (label: string) => (screen.getByLabelText(label) as HTMLInputElement).value

    fireEvent.change(screen.getByLabelText('Tool turns per Playbook step'), { target: { value: '25' } })
    fireEvent.change(screen.getByLabelText('Spend for one chat turn'), { target: { value: '3' } })
    fireEvent.click(within(saveBar()).getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(api.bulk).toHaveBeenCalledTimes(1))

    fireEvent.change(screen.getByLabelText('Tool turns per Playbook step'), { target: { value: '26' } })
    await act(async () => { land({ message: 'ok', settings: [] }) })
    await waitFor(() => expect(api.read).toHaveBeenCalledTimes(2))

    expect(valueOf('Tool turns per Playbook step')).toBe('26')
    expect(valueOf('Spend for one chat turn')).toBe('1')
    expect(saveBar()).toBeInTheDocument()
    api.bulk.mockResolvedValue({ message: 'ok', settings: [] })
    fireEvent.click(within(saveBar()).getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(api.bulk).toHaveBeenLastCalledWith([{ id: 11, value: '26', set_here: true }]))
  })

  it('sends the shown value chosen again on a row whose value comes from the environment', async () => {
    await openLimits()
    const alert = screen.getByLabelText('Warn when one Mission spends more than')

    fireEvent.change(alert, { target: { value: '10' } })
    fireEvent.change(alert, { target: { value: '5' } })
    fireEvent.click(within(saveBar()).getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(api.bulk).toHaveBeenCalledWith([{ id: 12, value: '5', set_here: true }]))
  })

  it('a row set here typed back to its value is no change', async () => {
    await openLimits()
    const turnCost = screen.getByLabelText('Spend for one chat turn')

    fireEvent.change(turnCost, { target: { value: '3' } })
    expect(saveBar()).toBeInTheDocument()
    fireEvent.change(turnCost, { target: { value: '1' } })
    expect(screen.queryByTestId(ADVANCED_SAVE_BAR_TEST_ID)).toBeNull()
  })

  it('a secret row is never prefilled and saves on its own, outside Save', async () => {
    await openLimits({ ...TURNS, is_sensitive: true, value: null, default_value: null, is_set: false })

    const field = screen.getByLabelText('New value for Tool turns per Playbook step')
    expect(field).toHaveValue('')
    fireEvent.change(field, { target: { value: 'abc' } })
    expect(screen.queryByTestId(ADVANCED_SAVE_BAR_TEST_ID)).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Save key' }))

    await waitFor(() => expect(api.saveSecret).toHaveBeenCalledWith(11, 'abc'))
    expect(api.bulk).not.toHaveBeenCalled()
  })

  it('asks the leave question when the person leaves the section with an edit', async () => {
    await openLimits()
    render(<a href="/settings/about">About</a>)

    fireEvent.change(screen.getByLabelText('Tool turns per Playbook step'), { target: { value: '25' } })
    fireEvent.click(screen.getByText('About'))

    expect(await screen.findByTestId(ADVANCED_LEAVE_DIALOG_TEST_ID)).toBeInTheDocument()
    expect(world.push).not.toHaveBeenCalled()
  })
})

describe('a failed read', () => {
  it('shows the failed state with Retry inside the card, and Retry reads again', async () => {
    api.read.mockRejectedValueOnce(new Error('offline'))
    show(<AdvancedCard section="limits" isOperator />)
    fireEvent.click(header())

    const failed = await screen.findByTestId('load-failed-card')
    expect(screen.getByTestId(ADVANCED_CARD_TEST_ID)).toContainElement(failed)
    expect(failed).toHaveTextContent('The advanced settings did not load')

    api.read.mockResolvedValue(readOf())
    fireEvent.click(within(failed).getByRole('button', { name: 'Retry' }))
    await screen.findAllByTestId('advanced-row')
    expect(api.read).toHaveBeenCalledTimes(2)
  })
})
