/**
 * PRD-293 US-410, D24 — Settings → Limits on the section frame: each limit nobody set here says what applies (the
 * spend limit: no limit; the per-address limit: none unless the policy plane is on; a server key's ceiling: its
 * value in force, which always applies); a value under 30 shows the server's sentence and marks nothing saved;
 * Save sends only the rows a person changed, each marked `set_here`, typing the value a default row shows
 * included; Reset is offered on a row set here only and asks first, and Reset this section takes back only the
 * rows set here, one at a time; a locked row cannot be edited and says why; the spend bar draws with a limit and
 * not without one; the leave question is asked with an unsaved change; a failed first read shows the failed card
 * with Retry and no form.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const system = vi.hoisted(() => ({
  getSettingsByCategory: vi.fn(), bulkUpdateSettings: vi.fn(), resetSetting: vi.fn(),
}))
const api = vi.hoisted(() => ({ request: vi.fn(), get: vi.fn(), put: vi.fn() }))
vi.mock('@/lib/api/system-settings', () => system)
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/limits',
}))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: { id: 'ws-1', role: 'owner' } }) }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

import { SECTION_LEAVE_DIALOG_TEST_ID, SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { LOCKED_BY_ENVIRONMENT } from '@/components/settings/parts/parts-copy'
import { NOT_SET_LINE, policyPlaneLine } from '../copy'
import { LimitsSection } from '../limits-section'
import { budget } from '../budget/__tests__/budget-fixture'
import { category, refusal, row } from './rows-fixture'

const SPEND = (extra = {}) => row(1, 'llm_cost_audit', 'spend_ceiling_usd', '', extra)
const REQUESTS = (extra = {}) => row(2, 'api_rate_limiting', 'requests_per_minute', '60', extra)
const SERVER_KEY = (extra = {}) => row(3, 'api_rate_limiting', 'server_key_requests_per_minute', '600', extra)
const ADVANCED = row(4, 'llm_cost_audit', 'mission_budget_alert_usd', '2.00')
const FLOOR = 'Choose at least 30 requests a minute. A lower limit would refuse the requests the app’s own pages make.'

function answer(rows = [SPEND(), REQUESTS(), SERVER_KEY()]) {
  const [spend, ...limits] = rows
  system.getSettingsByCategory.mockResolvedValue([
    category('api_rate_limiting', limits), category('llm_cost_audit', [spend, ADVANCED]),
  ])
}

function dailySpend(limit: number | null, spent = 13.4) {
  api.request.mockResolvedValue({
    limit_usd: limit, limit_source: limit === null ? null : 'setting', spent_today_usd: spent,
    spend_day_started_at: '2026-12-05T00:00:00+00:00', spend_day_ends_at: '2026-12-06T00:00:00+00:00',
  })
}

function renderSection({ readOnly = false, isOperator = true } = {}) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <LimitsSection isOperator={isOperator} readOnly={readOnly} />
      <a href="/settings/about">About</a>
    </QueryClientProvider>,
  )
}

const input = (label: string) => screen.findByLabelText(label) as Promise<HTMLInputElement>
const saveBar = () => screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)

beforeEach(() => {
  Object.values(system).forEach((fn) => fn.mockReset())
  Object.values(api).forEach((fn) => fn.mockReset())
  api.get.mockResolvedValue(budget())
  dailySpend(null)
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Settings → Limits, a limit nobody set here', () => {
  it('the spend limit reads as no limit, in words, and never draws a number or a zero', async () => {
    answer()
    renderSection()
    const field = await input('Daily spend limit')
    expect(field.value).toBe('')
    expect(field).toHaveAttribute('placeholder', 'No limit')
    expect(within(screen.getByTestId('limit-row-spend')).getByTestId('limit-status')).toHaveTextContent(NOT_SET_LINE)
    expect(within(screen.getByTestId('limit-row-spend')).getByTestId('source-chip-default')).toBeInTheDocument()
    expect(saveBar()).toBeNull()
  })

  it('reads a spend limit of 0 as no limit too', async () => {
    answer([SPEND({ value: '0', source: 'here' }), REQUESTS(), SERVER_KEY()])
    renderSection()
    expect((await input('Daily spend limit')).value).toBe('')
  })

  it('the per-address limit keeps its box empty and says it applies only while the policy plane is on', async () => {
    answer()
    renderSection()
    expect((await input('Requests a minute')).value).toBe('')
    const row = screen.getByTestId('limit-row-requests')
    expect(within(row).getByTestId('limit-status')).toHaveTextContent(policyPlaneLine('60', false))
    expect(within(row).getByTestId('limit-status')).toHaveTextContent(/policy plane/)
    expect(within(row).queryByText(NOT_SET_LINE)).toBeNull()
  })

  it('the per-address limit uses the server’s own sentence where the row carries one', async () => {
    const sentence = 'Applies once set here, or while the policy plane is on.'
    answer([SPEND(), REQUESTS({ help: sentence }), SERVER_KEY()])
    renderSection()
    await input('Requests a minute')
    expect(within(screen.getByTestId('limit-row-requests')).getByTestId('limit-status')).toHaveTextContent(sentence)
  })

  it('the per-address limit from the environment shows its value, says what applies, and that a save takes over', async () => {
    answer([SPEND(), REQUESTS({ value: '90', source: 'environment' }), SERVER_KEY()])
    renderSection()
    expect((await input('Requests a minute')).value).toBe('90')
    const lines = within(screen.getByTestId('limit-row-requests')).getAllByTestId('limit-status')
    expect(lines.map((line) => line.textContent)).toEqual([
      policyPlaneLine('90', true), 'Saving a value here takes over from the environment.',
    ])
  })

  it('a server key’s ceiling always applies: it shows the value in force, with no “Not set” line', async () => {
    answer()
    renderSection()
    expect((await input('Requests a minute for one server key')).value).toBe('600')
    const row = screen.getByTestId('limit-row-server-key')
    expect(within(row).queryByTestId('limit-status')).toBeNull()
    expect(within(row).queryByText(NOT_SET_LINE)).toBeNull()
    expect(within(row).getByTestId('source-chip-default')).toBeInTheDocument()
    expect(saveBar()).toBeNull()
  })
})

describe('Settings → Limits, the request limits', () => {
  it('names each by what it limits, in requests a minute, and draws no window rows', async () => {
    answer([
      SPEND(), REQUESTS({ value: '90', source: 'here' }), SERVER_KEY(),
      row(5, 'api_rate_limiting', 'window_seconds', '60'), row(6, 'api_rate_limiting', 'requests_per_window', '100'),
    ])
    renderSection()
    expect((await input('Requests a minute')).value).toBe('90')
    expect((await input('Requests a minute for one server key')).value).toBe('600')
    expect(screen.queryByText(/per window/i)).toBeNull()
    expect(screen.queryByText(/window duration/i)).toBeNull()
    expect(screen.queryByText(/window_seconds|requests_per_window/)).toBeNull()
  })
})

describe('Settings → Limits, the spend bar', () => {
  it('draws the bar from the daily-spend read when a limit is in force', async () => {
    answer([SPEND({ value: '20', source: 'here' }), REQUESTS(), SERVER_KEY()])
    dailySpend(20)
    renderSection()
    expect(await screen.findByRole('progressbar', { name: 'Spend used today' })).toHaveAttribute('aria-valuenow', '13.4')
    expect(screen.getByTestId('spend-figures')).toHaveTextContent('$13.40 of $20.00 · 67%')
    expect(api.request).toHaveBeenCalledWith('/api/kpi/daily-spend')
  })

  it('draws no bar without a limit, and says today’s spend in words', async () => {
    answer()
    renderSection()
    expect(await screen.findByText('$13.40. No limit is set.')).toBeInTheDocument()
    expect(screen.queryByRole('progressbar')).toBeNull()
  })

  it('says so in words when the spend cannot be read, and the rows still draw', async () => {
    answer()
    api.request.mockRejectedValue(new Error('offline'))
    renderSection()
    expect(await screen.findByText(/Today.s spend could not be read/)).toBeInTheDocument()
    expect((await input('Requests a minute')).value).toBe('')
  })
})

describe('Settings → Limits, saving', () => {
  it('shows the server’s sentence for a value under 30, keeps the edit and marks nothing saved', async () => {
    answer()
    system.bulkUpdateSettings.mockRejectedValue(refusal(422, FLOOR))
    renderSection()
    fireEvent.change(await input('Requests a minute'), { target: { value: '10' } })
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    expect(within(saveBar() as HTMLElement).getByRole('alert')).toHaveTextContent(FLOOR)
    expect((await input('Requests a minute')).value).toBe('10')
    expect(screen.queryByText('Saved')).toBeNull()
    expect(system.getSettingsByCategory).toHaveBeenCalledTimes(1)
  })

  it('a save that fails for another reason says it was not saved, never the server’s internal text', async () => {
    answer()
    system.bulkUpdateSettings.mockRejectedValue(refusal(500, 'Internal server error'))
    renderSection()
    fireEvent.change(await input('Requests a minute'), { target: { value: '120' } })
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    const alert = within(saveBar() as HTMLElement).getByRole('alert')
    expect(alert).toHaveTextContent(/not saved/i)
    expect(alert).not.toHaveTextContent('Internal server error')
    expect((await input('Requests a minute')).value).toBe('120')
  })

  it('sends only the rows a person changed, each marked as set here, then reads again', async () => {
    answer()
    system.bulkUpdateSettings.mockResolvedValue({ message: 'ok', settings: [] })
    renderSection()
    fireEvent.change(await input('Requests a minute'), { target: { value: '120' } })
    fireEvent.change(await input('Daily spend limit'), { target: { value: '25' } })
    fireEvent.change(await input('Daily spend limit'), { target: { value: '' } })
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    expect(system.bulkUpdateSettings).toHaveBeenCalledOnce()
    expect(system.bulkUpdateSettings).toHaveBeenCalledWith([{ id: 2, value: '120', set_here: true }])
    await waitFor(() => expect(system.getSettingsByCategory).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(saveBar()).toBeNull())
  })

  it('typing the default into the unset per-address limit sends it, so it becomes Set here', async () => {
    answer()
    system.bulkUpdateSettings.mockResolvedValue({ message: 'ok', settings: [] })
    renderSection()
    fireEvent.change(await input('Requests a minute'), { target: { value: '60' } })
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    expect(system.bulkUpdateSettings).toHaveBeenCalledWith([{ id: 2, value: '60', set_here: true }])
  })

  it('retyping the value a server key’s ceiling shows, while it is not set here, sends it as set here', async () => {
    answer()
    system.bulkUpdateSettings.mockResolvedValue({ message: 'ok', settings: [] })
    renderSection()
    const field = await input('Requests a minute for one server key')
    fireEvent.change(field, { target: { value: '' } })
    expect(saveBar()).toBeNull()
    fireEvent.change(field, { target: { value: '600' } })
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    expect(system.bulkUpdateSettings).toHaveBeenCalledWith([{ id: 3, value: '600', set_here: true }])
  })

  it('retyping the value a row set here already holds is no change', async () => {
    answer([SPEND(), REQUESTS({ value: '120', source: 'here' }), SERVER_KEY()])
    renderSection()
    const field = await input('Requests a minute')
    fireEvent.change(field, { target: { value: '' } })
    fireEvent.change(field, { target: { value: '120' } })
    expect(saveBar()).toBeNull()
  })

  it('says, as a limit set here is emptied, that an empty box is not saved and Reset removes it', async () => {
    answer([SPEND({ value: '25', source: 'here' }), REQUESTS(), SERVER_KEY()])
    renderSection()
    const field = await input('Daily spend limit')
    fireEvent.change(field, { target: { value: '' } })

    const row = within(screen.getByTestId('limit-row-spend'))
    expect(row.getByTestId('limit-cleared')).toHaveTextContent('An empty box is not saved, so this limit stays. To remove it, use Reset.')
    expect(row.queryByText(NOT_SET_LINE)).toBeNull()
    expect(saveBar()).toBeNull()
    fireEvent.change(field, { target: { value: '30' } })
    expect(row.queryByTestId('limit-cleared')).toBeNull()
  })

  it('says, as a limit in force but not set here is emptied, that the limit in force stays', async () => {
    answer()
    renderSection()
    fireEvent.change(await input('Requests a minute for one server key'), { target: { value: ' ' } })
    expect(within(screen.getByTestId('limit-row-server-key')).getByTestId('limit-cleared'))
      .toHaveTextContent('An empty box is not saved, so the limit in force stays.')
  })

  it('says nothing of an empty box on a limit nobody set', async () => {
    answer()
    renderSection()
    const field = await input('Daily spend limit')
    fireEvent.change(field, { target: { value: '25' } })
    fireEvent.change(field, { target: { value: '' } })
    expect(screen.queryByTestId('limit-cleared')).toBeNull()
  })

  it('asks before leaving the section with an unsaved change', async () => {
    answer()
    renderSection()
    fireEvent.change(await input('Requests a minute'), { target: { value: '120' } })
    fireEvent.click(screen.getByText('About'))
    expect(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeInTheDocument()
  })
})

describe('Settings → Limits, where a value comes from', () => {
  it('offers Reset on a row set here only, and asks first before the one-row reset', async () => {
    answer([SPEND({ value: '20', source: 'here' }), REQUESTS(), SERVER_KEY({ source: 'environment' })])
    system.resetSetting.mockResolvedValue({ message: 'ok', settings: [] })
    renderSection()
    fireEvent.click(await screen.findByRole('button', { name: 'Reset Daily spend limit' }))
    expect(screen.queryByRole('button', { name: 'Reset Requests a minute' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Reset Requests a minute for one server key' })).toBeNull()
    expect(system.resetSetting).not.toHaveBeenCalled()
    expect(screen.getByText('Reset Daily spend limit to its default?')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('checkbox'))
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Reset' })) })
    expect(system.resetSetting).toHaveBeenCalledWith('llm_cost_audit', 'spend_ceiling_usd')
  })

  it('Reset this section takes back the rows set here, one at a time, and nothing else', async () => {
    answer([SPEND({ value: '20', source: 'here' }), REQUESTS({ value: '120', source: 'here' }), SERVER_KEY({ source: 'environment' })])
    system.resetSetting.mockResolvedValue({ message: 'ok', settings: [] })
    renderSection()
    await input('Requests a minute')
    expect(screen.queryByText(/Reset All Settings/i)).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Reset this section' }))
    expect(within(screen.getByTestId('confirm-changes')).getAllByRole('listitem')).toHaveLength(2)
    fireEvent.click(screen.getByRole('checkbox'))
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Reset' })) })
    expect(system.resetSetting).toHaveBeenCalledTimes(2)
    expect(system.resetSetting).toHaveBeenCalledWith('llm_cost_audit', 'spend_ceiling_usd')
    expect(system.resetSetting).toHaveBeenCalledWith('api_rate_limiting', 'requests_per_minute')
    await waitFor(() => expect(system.getSettingsByCategory).toHaveBeenCalledTimes(2))
  })

  it('draws a row the install’s lock holds as the locked row: no edit, and the reason', async () => {
    answer([SPEND(), REQUESTS({ value: '120', source: 'environment', locked: true }), SERVER_KEY()])
    renderSection()
    const field = await input('Requests a minute')
    expect(field.value).toBe('120')
    expect(field).toBeDisabled()
    expect(within(screen.getByTestId('limit-row-requests')).getByText(LOCKED_BY_ENVIRONMENT)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Reset Requests a minute' })).toBeNull()
    expect(await input('Requests a minute for one server key')).not.toBeDisabled()
  })

})

describe('Settings → Limits, who has which card (PRD-307)', () => {
  it('an operator who only reads the workspace still changes the install’s limits, and reads the workspace’s', async () => {
    answer()
    api.get.mockResolvedValue(budget({ daily_limit_usd: 25 }))
    system.bulkUpdateSettings.mockResolvedValue({ message: 'ok', settings: [] })
    renderSection({ readOnly: true })
    const own = within(await screen.findByTestId('budget-card'))
    expect(own.queryByRole('textbox')).toBeNull()
    expect(own.getByTestId('budget-row-day')).toHaveTextContent('$25.00 a day')
    fireEvent.change(await input('Requests a minute'), { target: { value: '120' } })
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    expect(system.bulkUpdateSettings).toHaveBeenCalledWith([{ id: 2, value: '120', set_here: true }])
    expect(api.put).not.toHaveBeenCalled()
  })

  it.each([false, true])('someone who is not the operator has the workspace’s card only, and makes no install read (read-only: %s)', async (readOnly) => {
    renderSection({ isOperator: false, readOnly })
    expect(await screen.findByTestId('budget-card')).toBeInTheDocument()
    expect(screen.queryByTestId('limits-card')).toBeNull()
    expect(screen.queryByTestId('limits-sources')).toBeNull()
    expect(system.getSettingsByCategory).not.toHaveBeenCalled()
    expect(api.request).not.toHaveBeenCalled()
  })

  it('marks the operator’s card as the install’s', async () => {
    answer()
    renderSection()
    expect(within(await screen.findByTestId('limits-card')).getByTestId('install-chip')).toBeInTheDocument()
    expect(within(await screen.findByTestId('budget-card')).queryByTestId('install-chip')).toBeNull()
  })

  it('a workspace read that failed shows in its own place with Retry, beside a usable install card', async () => {
    answer()
    api.get.mockRejectedValue(new Error('offline'))
    renderSection()
    const failed = await screen.findByTestId('budget-failed')
    expect(await input('Requests a minute')).toBeInTheDocument()
    expect(screen.queryByTestId('budget-card')).toBeNull()
    api.get.mockResolvedValue(budget())
    fireEvent.click(within(failed).getByRole('button', { name: 'Retry' }))
    expect(await screen.findByTestId('budget-card')).toBeInTheDocument()
  })
})

describe('Settings → Limits, a failed read', () => {
  it('shows the failed card with Retry and no form; Retry reads again', async () => {
    system.getSettingsByCategory.mockRejectedValue(new Error('offline'))
    renderSection()
    expect(await screen.findByText('Limits did not load')).toBeInTheDocument()
    expect(screen.queryByTestId('limits-card')).toBeNull()
    expect(saveBar()).toBeNull()
    answer()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByTestId('limits-card')).toBeInTheDocument()
  })

  it('treats a list without a limit row as failed, never as an empty form', async () => {
    system.getSettingsByCategory.mockResolvedValue([category('api_rate_limiting', [REQUESTS()])])
    renderSection()
    expect(await screen.findByText('Limits did not load')).toBeInTheDocument()
    expect(screen.queryByTestId('limits-card')).toBeNull()
  })
})

describe('Settings → Limits, typing while a save is out', () => {
  it('keeps a value typed during the save, unsaved, and clears only what was sent', async () => {
    answer()
    let finish: () => void = () => undefined
    system.bulkUpdateSettings.mockReturnValue(new Promise((resolve) => { finish = () => resolve({ message: 'ok', settings: [] }) }))
    renderSection()
    fireEvent.change(await input('Requests a minute'), { target: { value: '120' } })
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    fireEvent.change(await input('Requests a minute'), { target: { value: '150' } })
    await act(async () => { finish() })
    await waitFor(() => expect(system.getSettingsByCategory).toHaveBeenCalledTimes(2))
    expect((await input('Requests a minute')).value).toBe('150')
    expect(saveBar()).not.toBeNull()
  })
})
