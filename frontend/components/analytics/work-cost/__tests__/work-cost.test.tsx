/**
 * PRD-307 Wave 3 — "What the work cost" on LLM & Costs: a figure that does not exist is a dash with its reason, a
 * subscription's work is never "$0.00", and a read that failed says so with a button to try again.
 */
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

const api = vi.hoisted(() => ({ request: vi.fn(), workspace: null as string | null }))

vi.mock('@/lib/api-client', () => ({
  apiClient: { request: api.request },
  getAdminWorkspaceOverride: () => api.workspace,
}))

import { workCostKey, workCostPeriod, type FinishedWorkCost, type WorkCostData } from '@/hooks/use-work-cost'
import { eachText, failedNote, finishedNote, playbookFailedText } from '@/lib/work-cost'
import { WorkCost } from '../work-cost'

const work = (over: Partial<FinishedWorkCost> = {}): FinishedWorkCost => ({
  finished: 3, finished_on_plan: 0, ended_cost_usd: 1.05, cost_per_finished_usd: 0.35, ...over,
})

const OPEN = { open: true, onOpenChange: () => {} }

const COST: WorkCostData = {
  period: '30d',
  total_cost_usd: 6.85,
  tasks: work(),
  missions: work({ finished: 2, finished_on_plan: 2, ended_cost_usd: 0, cost_per_finished_usd: null }),
  playbook_runs: work({ finished: 0, ended_cost_usd: 0.4, cost_per_finished_usd: null }),
  failed_cost_usd: 0.4,
  failed_tokens: 5200,
  wasted_spend_pct: 5.8,
  outcomes: [
    { outcome: 'finished', pieces: 5, cost_usd: 1.05, tokens: 91_000, plan_tokens: 40_000 },
    { outcome: 'failed', pieces: 1, cost_usd: 0.4, tokens: 5200, plan_tokens: 0 },
    { outcome: 'stopped', pieces: 1, cost_usd: 0, tokens: 800, plan_tokens: 800 },
    { outcome: 'open', pieces: 0, cost_usd: 0, tokens: 0, plan_tokens: 0 },
    { outcome: 'other', pieces: null, cost_usd: 5.4, tokens: 610_000, plan_tokens: 0 },
  ],
  playbooks: [
    { recipe_id: 7, name: 'Weekly menu', runs: 4, success_runs: 3, failed_runs: 1, plan_runs: 0, total_cost_usd: 1.6,
      cost_per_success_usd: 0.5333, failed_cost_usd: 0.4, failed_plan_runs: 0, tokens: 9000 },
    { recipe_id: 8, name: 'Stock count', runs: 2, success_runs: 2, failed_runs: 0, plan_runs: 2, total_cost_usd: 0,
      cost_per_success_usd: null, failed_cost_usd: 0, failed_plan_runs: 0, tokens: 700 },
  ],
  playbooks_total: 2,
}

function show(node: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}>{node}</QueryClientProvider>)
}

const figure = (label: string) => screen.getByText(label).parentElement as HTMLElement
const rowOf = (name: string | RegExp) => screen.getByRole('cell', { name }).closest('tr') as HTMLElement

beforeEach(() => {
  api.request.mockReset()
  api.workspace = null
})
afterEach(cleanup)

describe('What the work cost', () => {
  it('asks for the range of the page and shows the cost of one finished task and of failed work', async () => {
    api.request.mockResolvedValue(COST)
    show(<WorkCost opening={OPEN} days={30} />)

    expect(await screen.findByText('$0.35')).toBeInTheDocument()
    expect(api.request).toHaveBeenCalledWith('/api/kpi/roi-summary?period=30d')
    expect(within(figure('One finished ticket')).getByText('3 finished')).toBeInTheDocument()
    expect(within(figure('Spent on failed work')).getByText('$0.40')).toBeInTheDocument()
    expect(within(figure('Spent on failed work')).getByText('6% of all spend')).toBeInTheDocument()
  })

  it('shows a dash and the reason where there is no average, never $0', async () => {
    api.request.mockResolvedValue(COST)
    show(<WorkCost opening={OPEN} days={30} />)

    const missions = figure((await screen.findByText('One finished Mission')).textContent as string)
    expect(missions).toHaveTextContent('—')
    expect(missions).toHaveTextContent('2 finished, all on a subscription')
    expect(figure('One successful Playbook run')).toHaveTextContent('None finished')
    expect(missions).not.toHaveTextContent('$')
  })

  it('gives each outcome and each Playbook its cost, and says "plan" where a subscription paid', async () => {
    api.request.mockResolvedValue(COST)
    show(<WorkCost opening={OPEN} days={7} />)

    await screen.findByText('Weekly menu')
    expect(rowOf(/^Everything else/)).toHaveTextContent('$5.40')
    expect(rowOf('Cancelled or closed')).toHaveTextContent('plan')
    expect(rowOf(/^Still open/)).toHaveTextContent('$0.00')
    expect(rowOf('Weekly menu')).toHaveTextContent('$1.60')
    expect(rowOf('Weekly menu')).toHaveTextContent('$0.5333')
    expect(rowOf('Stock count')).toHaveTextContent('plan')
    expect(screen.queryByText(/more that cost less/)).not.toBeInTheDocument()
  })

  it('says how many Playbooks are not shown', async () => {
    api.request.mockResolvedValue({ ...COST, playbooks_total: 14 })
    show(<WorkCost opening={OPEN} days={90} />)

    expect(await screen.findByText('And 12 more that cost less.')).toBeInTheDocument()
  })

  it('says a failed read failed, shows no figure, and reads again on the button', async () => {
    api.request.mockRejectedValueOnce(new Error('500')).mockResolvedValueOnce(COST)
    show(<WorkCost opening={OPEN} days={30} />)

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent('What the work cost did not load')
    expect(screen.getByTestId('costs-work')).not.toHaveTextContent('$')

    await userEvent.click(within(alert).getByRole('button', { name: 'Retry' }))
    expect(await screen.findByText('$0.35')).toBeInTheDocument()
    await waitFor(() => expect(screen.queryByRole('alert')).not.toBeInTheDocument())
  })

  it('says so when no work used a model', async () => {
    const outcomes = COST.outcomes.map((line) => ({ ...line, cost_usd: 0, tokens: 0, plan_tokens: 0 }))
    api.request.mockResolvedValue({ ...COST, outcomes, playbooks: [], playbooks_total: 0 })
    show(<WorkCost opening={OPEN} days={30} />)

    expect(await screen.findByText('No work used a model in this period.')).toBeInTheDocument()
  })
})

describe('the read and the wording', () => {
  it('reads the period of the range, under the page key that Refresh and an admin workspace switch use', () => {
    expect([1, 7, 30, 90].map(workCostPeriod)).toEqual(['1d', '7d', '30d', '90d'])
    expect(workCostKey('7d')).toEqual(['unified-analytics', 'own', 'work-cost', '7d'])
    api.workspace = 'ws-2'
    expect(workCostKey('7d')).toEqual(['unified-analytics', 'ws-2', 'work-cost', '7d'])
  })

  it('never rounds a real cost to nothing', () => {
    expect([eachText(null), eachText(0.0042), eachText(0.00001), eachText(1.234)]).toEqual(
      ['—', '$0.0042', '<$0.0001', '$1.23'])
  })

  it('says what failed work cost, and that a small share is not none', () => {
    expect(failedNote({ ...COST, wasted_spend_pct: 0.3 })).toBe('Under 1% of all spend')
    expect(failedNote({ ...COST, failed_cost_usd: 0, wasted_spend_pct: 0 })).toBe('5.2K tokens, with no dollar cost')
    expect(failedNote({ ...COST, failed_cost_usd: 0, failed_tokens: 0 })).toBe('Nothing failed')
  })

  it('says "plan" for failed runs only when a subscription paid for all of them', () => {
    const [menu, stock] = COST.playbooks
    expect(playbookFailedText({ ...stock, failed_runs: 1, failed_plan_runs: 1 })).toBe('plan')
    expect(playbookFailedText({ ...menu, failed_runs: 2, failed_plan_runs: 1 })).toBe('$0.40')
    expect(playbookFailedText(stock)).toBe('$0.00')
  })

  it('says why an average is exactly zero', () => {
    expect(finishedNote(work({ cost_per_finished_usd: 0, ended_cost_usd: 0 }))).toBe(
      '3 finished. Free models, or no known price')
    expect(finishedNote(work({ finished_on_plan: 1 }))).toBe('3 finished, 1 of them on a subscription')
  })
})
