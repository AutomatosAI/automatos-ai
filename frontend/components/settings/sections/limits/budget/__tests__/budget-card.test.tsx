/**
 * PRD-307 §10.1, §10.5 — Settings → Limits, the workspace's spending limit: with no limit, under, near, at and over
 * it, for someone who manages the workspace and for someone who only reads it; what a save sends; a save that asks
 * the person to confirm it's them, and one they closed; and a read that failed, which shows no form to save.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ request: vi.fn(), get: vi.fn(), put: vi.fn() }))
const stepUp = vi.hoisted(() => ({ runs: 0, cancel: false }))
const world = vi.hoisted(() => ({ workspaceId: 'ws-1' }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/limits',
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: { id: world.workspaceId, role: 'owner' } }) }))
vi.mock('@/lib/theme-host/api', async (importOriginal) => {
  const real = await importOriginal<typeof import('@/lib/theme-host/api')>()
  return {
    ...real,
    useStepUp: (action: (...args: unknown[]) => Promise<unknown>) => async (...args: unknown[]) => {
      stepUp.runs += 1
      if (stepUp.cancel) throw Object.assign(new Error('closed'), { code: real.STEP_UP_CANCELLED_CODE })
      return action(...args)
    },
  }
})

import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { STEP_UP_CANCELLED_MESSAGE } from '@/lib/theme-host/api'
import { LimitsSection } from '../../limits-section'
import { BUDGET_PATH } from '../budget-api'
import { MONTHLY_FIRST, NEAR_LINE, NOT_AN_AMOUNT, REACHED_STOPS, REACHED_WARNS, STOP_HELP, WARN_HELP } from '../copy'
import { budget } from './budget-fixture'

function section(client: QueryClient, readOnly: boolean) {
  return (
    <QueryClientProvider client={client}>
      <LimitsSection isOperator={false} readOnly={readOnly} />
    </QueryClientProvider>
  )
}

async function show(answer: ReturnType<typeof budget>, readOnly = false) {
  api.get.mockResolvedValue(answer)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const view = render(section(client, readOnly))
  await screen.findByTestId('budget-card')
  return { ...view, client }
}

const saveBar = () => screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)
const box = (label: string) => screen.getByLabelText(label) as HTMLInputElement
const type = (label: string, value: string) => fireEvent.change(box(label), { target: { value } })
const save = () => act(async () => {
  fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' }))
})

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset())
  Object.assign(stepUp, { runs: 0, cancel: false })
  world.workspaceId = 'ws-1'
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('for someone who manages the workspace', () => {
  it('with no limit: two empty boxes, the spend in words, no bar, and no question of what happens at the limit', async () => {
    await show(budget({ today: 13.4 }))
    expect(box('Daily limit').value).toBe('')
    expect(box('Daily limit')).toHaveAttribute('placeholder', 'No limit')
    expect(box('Monthly limit').value).toBe('')
    expect(screen.getByTestId('budget-figures-day')).toHaveTextContent('$13.40. No limit is set.')
    expect(screen.queryByRole('progressbar')).toBeNull()
    expect(screen.queryByTestId('budget-row-at-limit')).toBeNull()
    expect(saveBar()).toBeNull()
  })

  it('says before a first limit is saved that chat stops too, and how soon a change applies', async () => {
    await show(budget())
    type('Daily limit', '25')
    expect(screen.getByTestId('budget-row-at-limit')).toHaveTextContent(STOP_HELP)
    expect(STOP_HELP).toMatch(/chat/)
    expect(screen.getByTestId('budget-notes')).toHaveTextContent('within 30 seconds')
  })

  it('a daily limit above the monthly one is noted, and is saved all the same', async () => {
    await show(budget({ monthly_limit_usd: 20 }))
    expect(screen.queryByTestId('budget-monthly-first')).toBeNull()
    type('Daily limit', '30')
    expect(screen.getByTestId('budget-monthly-first')).toHaveTextContent(MONTHLY_FIRST)
    api.put.mockResolvedValue(budget({ daily_limit_usd: 30, monthly_limit_usd: 20 }))
    await save()
    expect(api.put).toHaveBeenCalledWith(BUDGET_PATH, { daily_limit_usd: 30, monthly_limit_usd: 20, hard_stop: true })
  })

  it('under the limit: the figures, the bar and when it resets, in UTC', async () => {
    await show(budget({ daily_limit_usd: 20, monthly_limit_usd: 100, today: 5, thisMonth: 40 }))
    expect(screen.getByTestId('budget-figures-day')).toHaveTextContent('$5.00 of $20.00 · 25%')
    expect(screen.getByRole('progressbar', { name: 'Spend today against the daily limit' })).toHaveAttribute('aria-valuenow', '5')
    expect(screen.getByRole('progressbar', { name: 'Spend this month against the monthly limit' })).toHaveAttribute('aria-valuemax', '100')
    expect(screen.getByTestId('budget-state-day')).toHaveAttribute('data-state', 'under')
    expect(screen.getByTestId('budget-state-day')).toHaveTextContent(/^Resets 23 Dec 2026.* 00:00 UTC\.$/)
    expect(screen.getByTestId('budget-state-month')).toHaveTextContent(/^Resets 1 Jan 2027.* 00:00 UTC\.$/)
  })

  it('near the limit says so', async () => {
    await show(budget({ daily_limit_usd: 20, today: 16 }))
    expect(screen.getByTestId('budget-state-day')).toHaveTextContent(NEAR_LINE)
  })

  it.each([['at', 20], ['over', 23.5]])('%s the limit says work has stopped, and the bar stays full', async (_name, today) => {
    await show(budget({ daily_limit_usd: 20, today }))
    expect(screen.getByTestId('budget-state-day')).toHaveTextContent(REACHED_STOPS)
    expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '20')
    expect(screen.getByTestId('budget-figures-day')).toHaveTextContent(`$${today.toFixed(2)} of $20.00`)
  })

  it('over a limit that only warns says that work goes on', async () => {
    await show(budget({ daily_limit_usd: 20, today: 30, hard_stop: false }))
    expect(screen.getByTestId('budget-state-day')).toHaveTextContent(REACHED_WARNS)
    expect(screen.getByRole('radio', { name: 'Only warn' })).toBeChecked()
    expect(screen.getByTestId('budget-row-at-limit')).toHaveTextContent(WARN_HELP)
  })

  it('says how many calls have no known price', async () => {
    await show(budget({ monthly_limit_usd: 100, unpriced: 3 }))
    expect(screen.getByTestId('budget-unpriced')).toHaveTextContent('3 calls this month have no known price')
  })
})

describe('for someone who only reads the workspace', () => {
  it('with no limit: "No limit" as text, and nothing to change', async () => {
    await show(budget(), true)
    expect(within(screen.getByTestId('budget-row-day')).getByTestId('setting-row-value')).toHaveTextContent('No limit')
    expect(screen.queryByRole('textbox')).toBeNull()
    expect(screen.queryByTestId('budget-row-at-limit')).toBeNull()
  })

  it.each([['under', 5, 'Resets 23 Dec 2026'], ['near', 17, NEAR_LINE], ['at', 20, REACHED_STOPS], ['over', 31, REACHED_STOPS]])(
    '%s the limit: the limit, the choice and the spend as text, no control and no Save', async (_name, today, line) => {
      await show(budget({ daily_limit_usd: 20, today }), true)
      expect(within(screen.getByTestId('budget-row-day')).getByTestId('setting-row-value')).toHaveTextContent('$20.00 a day')
      expect(within(screen.getByTestId('budget-row-at-limit')).getByTestId('setting-row-value')).toHaveTextContent('Stop work')
      expect(screen.getByTestId('budget-state-day')).toHaveTextContent(line)
      expect(screen.queryByRole('textbox')).toBeNull()
      expect(screen.queryByRole('radio')).toBeNull()
      expect(saveBar()).toBeNull()
    },
  )
})

describe('saving', () => {
  it('sends both limits and the choice through the confirmation, and shows the answer', async () => {
    await show(budget({ monthly_limit_usd: 100 }))
    api.put.mockResolvedValue(budget({ daily_limit_usd: 25, monthly_limit_usd: 100, hard_stop: false }))
    type('Daily limit', '25')
    fireEvent.click(screen.getByRole('radio', { name: 'Only warn' }))
    await save()
    expect(stepUp.runs).toBe(1)
    expect(api.put).toHaveBeenCalledExactlyOnceWith(BUDGET_PATH, { daily_limit_usd: 25, monthly_limit_usd: 100, hard_stop: false })
    await waitFor(() => expect(saveBar()).toBeNull())
    expect(box('Daily limit').value).toBe('25')
    expect(screen.getByTestId('budget-figures-day')).toHaveTextContent('$5.00 of $25.00')
  })

  it('emptying both boxes removes the limit', async () => {
    await show(budget({ daily_limit_usd: 25 }))
    api.put.mockResolvedValue(budget())
    type('Daily limit', '')
    await save()
    expect(api.put).toHaveBeenCalledWith(BUDGET_PATH, { daily_limit_usd: null, monthly_limit_usd: null, hard_stop: true })
  })

  it('an amount that does not read says why and cannot be saved', async () => {
    await show(budget())
    type('Daily limit', '-3')
    expect(within(screen.getByTestId('budget-row-day')).getByRole('alert')).toHaveTextContent(NOT_AN_AMOUNT)
    expect(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })).toBeDisabled()
    expect(api.put).not.toHaveBeenCalled()
  })

  it('a closed confirmation says nothing was changed, and keeps what was typed', async () => {
    await show(budget())
    stepUp.cancel = true
    type('Daily limit', '25')
    await save()
    expect(within(saveBar() as HTMLElement).getByRole('alert')).toHaveTextContent(STEP_UP_CANCELLED_MESSAGE)
    expect(api.put).not.toHaveBeenCalled()
    expect(box('Daily limit').value).toBe('25')
  })

  it('a refusal shows the server’s sentence; a server fault never shows its text', async () => {
    await show(budget())
    type('Daily limit', '25')
    api.put.mockRejectedValue(Object.assign(new Error('HTTP 403'), { status: 403, body: { detail: 'Only an owner or admin can.' } }))
    await save()
    expect(within(saveBar() as HTMLElement).getByRole('alert')).toHaveTextContent('Only an owner or admin can.')
    api.put.mockRejectedValue(Object.assign(new Error('relation is missing'), { status: 500 }))
    await save()
    expect(within(saveBar() as HTMLElement).getByRole('alert')).not.toHaveTextContent('relation is missing')
  })
})

describe('reading', () => {
  it('a failed read shows the failed card with Retry, and no form to save over a limit', async () => {
    api.get.mockRejectedValue(new Error('offline'))
    render(section(new QueryClient({ defaultOptions: { queries: { retry: false } } }), false))
    expect(await screen.findByText('Limits did not load')).toBeInTheDocument()
    expect(screen.queryByTestId('budget-card')).toBeNull()
    expect(saveBar()).toBeNull()
    api.get.mockResolvedValue(budget())
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByTestId('budget-card')).toBeInTheDocument()
  })

  it('never shows one workspace’s limit in another', async () => {
    const { client, rerender } = await show(budget({ daily_limit_usd: 25 }))
    api.get.mockReturnValue(new Promise(() => undefined))
    world.workspaceId = 'ws-2'
    rerender(section(client, false))
    expect(screen.queryByTestId('budget-card')).toBeNull()
  })
})
