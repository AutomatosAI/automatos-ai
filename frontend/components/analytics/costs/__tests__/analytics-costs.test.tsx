/**
 * PRD-315 6.6: LLM & Costs.
 * - one range, the page's, reaches every read on it, and no block has a range of its own;
 * - the total and the trend stay open; each other block is closed and says its total in a line;
 * - a block that could not be read starts open with Retry, and shows no zero;
 * - the comparison shows the models chosen, never the catalogue they come from.
 */
import type { ReactNode } from 'react'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ModelRoute } from '@/components/models/model-types'

interface Read { data?: unknown; isLoading?: boolean; isError?: boolean }
const reads = vi.hoisted(() => ({
  current: {} as Record<string, Read>,
  asked: {} as Record<string, unknown[]>,
  refetch: {} as Record<string, () => void>,
}))
const role = vi.hoisted(() => ({ isSuperAdmin: false }))
const view = vi.hoisted(() => ({ studio: true }))
const picker = vi.hoisted(() => ({ onChange: null as null | ((routes: ModelRoute[]) => void) }))

vi.mock('@/hooks/use-unified-analytics', () => {
  const read = (name: string) => (...asked: unknown[]) => {
    reads.asked = { ...reads.asked, [name]: asked }
    return { isLoading: false, isError: false, refetch: reads.refetch[name], ...reads.current[name] }
  }
  return {
    useCostAnalyticsUnified: read('costs'),
    useDailyCostByModel: read('daily'),
    useCostProjections: read('projections'),
    useModelComparison: read('comparison'),
    useOpenRouterCredits: read('credits'),
    useOpenRouterKeyInfo: read('keyInfo'),
    useTriggerOpenRouterSync: () => ({ mutate: vi.fn(), isLoading: false, isSuccess: false, isError: false }),
  }
})
vi.mock('@/hooks/use-work-cost', () => ({
  useWorkCost: (...asked: unknown[]) => {
    reads.asked = { ...reads.asked, work: asked }
    return { isError: false, refetch: reads.refetch.work, ...reads.current.work }
  },
}))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: {} }) }))
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => view.studio }))
vi.mock('@/contexts/role-context', () => ({ useSystemRole: () => role }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: vi.fn() }, getAdminWorkspaceOverride: () => null }))
vi.mock('framer-motion', () => ({ motion: { div: ({ children }: { children?: ReactNode }) => <div>{children}</div> } }))
// The chart measures itself, which jsdom cannot: its box is under test here, and its lines in cost-series.test.ts.
vi.mock('recharts', async (actual) => ({ ...(await actual<typeof import('recharts')>()), ResponsiveContainer: () => null }))
vi.mock('@/components/models/model-multi-picker', () => ({
  ModelMultiPicker: ({ onChange }: { onChange: (routes: ModelRoute[]) => void }) => {
    picker.onChange = onChange
    return <div data-testid="model-multi-picker" />
  },
}))

import { AnalyticsCosts } from '../../analytics-costs'

const NONE_FAILED = { summary: false, routes: false, providers: false, byAgent: false, lanes: false, agents: false }
const model = (index: number, cost: number) => ({
  key: `m${index}@a`, model: `vendor/m${index}`, label: `m${index}`, provider: 'a', providerLabel: 'Provider A', billing: 'metered', requests: 10,
  inputTokens: 900, outputTokens: 100, cacheReadTokens: 0, totalCost: cost, errors: 0, avgLatencyMs: 900, avgCostPerRequest: cost / 10,
})
const COSTS = {
  failed: NONE_FAILED, someFailed: false, summaryFailed: false,
  summary: { totalTokens: 12_000, totalCost: 42.1, totalRequests: 120, cacheShare: 0, costPerTask: 0.35, mostExpensiveAgent: null },
  byModel: Array.from({ length: 12 }, (_, index) => model(index, index === 0 ? 31.1 : 1)),
  byProvider: [{ provider: 'a', label: 'Provider A', billing: 'metered', requests: 120, tokens: 12_000, cacheReadTokens: 0, cost: 42.1, errors: 2, avgLatencyMs: 1500, share: 1, routes: 12 }],
  byLane: [{ lane: 'chat', requests: 20, tokens: 2000, cost: 2.1, errors: 0, avgLatencyMs: null }, { lane: 'mission', requests: 100, tokens: 10_000, cost: 40, errors: 0, avgLatencyMs: null }],
  byAgent: [{ id: 6, name: 'Nova', status: 'active', modelLabel: 'm0', billing: 'metered', requests: 120, tokens: 12_000, cacheReadTokens: 0, cost: 42.1, errors: 0 }],
  costTrend: [{ date: '2026-01-01', total_cost: 42.1 }],
}
const PROJECTION = {
  current_period_cost: 42.1, daily_average: 1.4, projected_monthly: 42, change_percent: -10,
  projected_by_model: [{ key: 'm1@a', projected_monthly_cost: 1, current_period_cost: 1 }, { key: 'm0@a', projected_monthly_cost: 31, current_period_cost: 31 }],
  projected_by_provider: [],
}
const FINISHED = { finished: 3, finished_on_plan: 0, ended_cost_usd: 1.05, cost_per_finished_usd: 0.35 }
const WORK = {
  period: '30d', total_cost_usd: 42.1, tasks: FINISHED, missions: FINISHED, playbook_runs: FINISHED, failed_cost_usd: 0.4, failed_tokens: 5200,
  wasted_spend_pct: 1, outcomes: [{ outcome: 'finished', pieces: 9, cost_usd: 42.1, tokens: 12_000, plan_tokens: 0 }], playbooks: [], playbooks_total: 0,
}
const compared = (over: Record<string, unknown>) => ({
  model_id: 'vendor/m0', display_name: 'M Zero', provider: 'a', provider_label: 'Provider A', billing: 'metered', input_cost_per_1k: 0.003,
  output_cost_per_1k: 0.015, context_window: null, total_requests: 200, total_tokens: 9000, total_cost: 31.1, avg_latency_ms: 840,
  error_rate: 0.02, success_rate: 0.98, ...over,
})

const card = (id: string) => screen.getByTestId(`costs-${id}`)
const lineOf = (id: string) => within(card(id)).getByTestId('card-summary').textContent
const opener = (id: string) => within(card(id)).getAllByRole('button')[0]
const FOLDED = ['work', 'providers', 'lanes', 'models', 'agents', 'projections', 'comparison', 'openrouter']

/** Pick these models in the dialog. */
function choose(routes: ModelRoute[]) {
  fireEvent.click(opener('comparison'))
  fireEvent.click(screen.getByRole('button', { name: 'Choose models' }))
  act(() => picker.onChange?.(routes))
  fireEvent.click(screen.getByRole('button', { name: 'Compare' }))
}

beforeEach(() => {
  window.localStorage.clear()
  role.isSuperAdmin = false
  view.studio = true
  picker.onChange = null
  const names = ['work', 'costs', 'daily', 'projections', 'comparison', 'credits', 'keyInfo']
  reads.refetch = Object.fromEntries(names.map((name) => [name, vi.fn()]))
  reads.asked = {}
  reads.current = {
    work: { data: WORK },
    costs: { data: COSTS },
    daily: { data: { models: [], routes: [], series: [] } },
    projections: { data: PROJECTION },
    credits: { data: { total_credits: 50, total_usage: 10 } },
    keyInfo: { data: { limit: null, limit_remaining: null, usage_daily: 1, usage_weekly: 2, usage_monthly: 4, is_free_tier: false, rate_limit: {} } },
  }
})
afterEach(cleanup)

describe('the range at the top of the page', () => {
  it.each([[1, '24h'], [7, '7d'], [30, '30d'], [90, '90d']])('of %s days reaches every read', (days, period) => {
    render(<AnalyticsCosts days={days} />)
    expect(reads.asked.costs).toEqual([days])
    expect(reads.asked.work).toEqual([days])
    expect(reads.asked.daily).toEqual([period])
    expect(reads.asked.projections).toEqual([period])
    expect(reads.asked.comparison).toEqual([[], period])
  })

  it('is the only one: no block has a range of its own', () => {
    render(<AnalyticsCosts days={7} />)
    for (const name of ['1D', '7D', '30D', '90D']) expect(screen.queryByRole('button', { name })).toBeNull()
  })

  it('does not clear the models being compared when it changes', () => {
    const { rerender } = render(<AnalyticsCosts days={7} />)
    choose([{ model_id: 'vendor/m0', provider: 'a' }])
    reads.current = { ...reads.current, costs: { isLoading: true } }
    rerender(<AnalyticsCosts days={90} />)
    expect(screen.queryByTestId('costs-comparison')).toBeNull()
    reads.current = { ...reads.current, costs: { data: COSTS } }
    rerender(<AnalyticsCosts days={90} />)
    expect(reads.asked.comparison).toEqual([['vendor/m0@a'], '90d'])
  })
})

describe.each([['Studio', true], ['Classic', false]])('the blocks, in %s', (_style, studio) => {
  beforeEach(() => { view.studio = studio })

  it('show the total and the trend, and fold the rest to a line each', () => {
    render(<AnalyticsCosts days={30} />)
    expect(card('trend')).toHaveTextContent('$42.10 in the last 30 days')
    expect(screen.getByTestId('cost-trend-chart')).toBeVisible()
    for (const id of FOLDED) expect(opener(id)).toHaveAttribute('aria-expanded', 'false')
    expect(FOLDED.map(lineOf)).toEqual([
      '$42.10 in all, $0.40 of it on work that failed',
      '$42.10 on 1 provider',
      '$42.10 on 2 lanes',
      '$42.10 and 12.0K tokens on 12 models',
      '$42.10 on 1 agent',
      '$42.00 a month at this rate, down 10.0% on the period before',
      'Pick up to 4 models to set side by side',
      '$40.00 left now, 20% used',
    ])
  })
})

describe('an open block', () => {
  it('shows its first ten rows, then more, with no scroll box down', () => {
    render(<AnalyticsCosts days={30} />)
    fireEvent.click(opener('models'))
    const rows = () => within(within(card('models')).getByRole('table')).getAllByRole('row').length - 1
    expect(rows()).toBe(10)
    fireEvent.click(within(card('models')).getByRole('button', { name: 'Show more' }))
    expect(rows()).toBe(12)
    expect(document.querySelector('[class*="max-h-"]')).toBeNull()
  })

  it('stays open the next time the page is drawn', () => {
    render(<AnalyticsCosts days={30} />)
    fireEvent.click(opener('lanes'))
    cleanup()
    render(<AnalyticsCosts days={30} />)
    expect(opener('lanes')).toHaveAttribute('aria-expanded', 'true')
    expect(opener('providers')).toHaveAttribute('aria-expanded', 'false')
  })

  it('leaves the order of the projection it was handed alone', () => {
    render(<AnalyticsCosts days={30} />)
    fireEvent.click(opener('projections'))
    const items = within(within(card('projections')).getByRole('list', { name: 'A month at this rate, by model' })).getAllByRole('listitem')
    expect(items[0]).toHaveTextContent('$31.00/mo')
    expect(PROJECTION.projected_by_model[0].key).toBe('m1@a')
  })
})

describe('a block that could not be read', () => {
  it('starts open, says so with Retry, and shows no figure', () => {
    reads.current = { ...reads.current, costs: { data: { ...COSTS, byAgent: [], someFailed: true, failed: { ...NONE_FAILED, byAgent: true } } } }
    render(<AnalyticsCosts days={30} />)
    expect(opener('agents')).toHaveAttribute('aria-expanded', 'true')
    const alert = within(card('agents')).getByRole('alert')
    expect(alert).toHaveTextContent('The spend by agent did not load')
    expect(card('agents')).not.toHaveTextContent('$0')
    fireEvent.click(within(alert).getByRole('button', { name: 'Retry' }))
    expect(reads.refetch.costs).toHaveBeenCalledTimes(1)
    expect(opener('providers')).toHaveAttribute('aria-expanded', 'false')
  })

  it('stays open once Retry has brought its figures', () => {
    reads.current = { ...reads.current, projections: { isError: true } }
    const { rerender } = render(<AnalyticsCosts days={30} />)
    fireEvent.click(within(card('projections')).getByRole('button', { name: 'Retry' }))
    expect(reads.refetch.projections).toHaveBeenCalledTimes(1)
    reads.current = { ...reads.current, projections: { data: PROJECTION } }
    rerender(<AnalyticsCosts days={30} />)
    expect(opener('projections')).toHaveAttribute('aria-expanded', 'true')
  })

  it('is what the work cost too, which asks again for itself alone', () => {
    reads.current = { ...reads.current, work: { isError: true } }
    render(<AnalyticsCosts days={30} />)
    expect(opener('work')).toHaveAttribute('aria-expanded', 'true')
    expect(card('work')).not.toHaveTextContent('$')
    fireEvent.click(within(card('work')).getByRole('button', { name: 'Retry' }))
    expect(reads.refetch.work).toHaveBeenCalledTimes(1)
    expect(reads.refetch.costs).not.toHaveBeenCalled()
  })

  it('is the trend too, which asks again for itself alone', () => {
    reads.current = { ...reads.current, daily: { isError: true } }
    render(<AnalyticsCosts days={30} />)
    expect(within(card('trend')).getByRole('alert')).toHaveTextContent('The cost by model did not load')
    fireEvent.click(within(card('trend')).getByRole('button', { name: 'Retry' }))
    expect(reads.refetch.daily).toHaveBeenCalledTimes(1)
    expect(reads.refetch.costs).not.toHaveBeenCalled()
  })

  it('leaves the total out of the trend, and the shares out of the tables, when the total was not read', () => {
    const failed = { ...NONE_FAILED, summary: true }
    const summary = { ...COSTS.summary, totalCost: 0, totalTokens: 0, totalRequests: 0, costPerTask: 0 }
    reads.current = { ...reads.current, costs: { data: { ...COSTS, summary, someFailed: true, failed } } }
    render(<AnalyticsCosts days={30} />)
    expect(card('trend')).not.toHaveTextContent('$0.00')
    expect(card('models')).not.toHaveTextContent('0%')
    expect(card('providers')).not.toHaveTextContent('of spend')
  })
})

describe('the comparison', () => {
  it('shows the models chosen, with their rates as percentages, and never the catalogue', () => {
    reads.current = { ...reads.current, comparison: { data: [compared({}), compared({ model_id: 'vendor/m1', display_name: 'M One', total_requests: 0, error_rate: 0, success_rate: 1 })] } }
    render(<AnalyticsCosts days={30} />)
    expect(screen.queryByTestId('model-multi-picker')).toBeNull()
    choose([{ model_id: 'vendor/m0', provider: 'a' }, { model_id: 'vendor/m1', provider: 'a' }])
    expect(screen.queryByTestId('model-multi-picker')).toBeNull()
    expect(reads.asked.comparison).toEqual([['vendor/m0@a', 'vendor/m1@a'], '30d'])
    const chosen = within(card('comparison')).getByRole('list', { name: 'Models compared' })
    expect(within(chosen).getAllByRole('listitem').map((item) => item.textContent)).toEqual(['m0', 'm1'])
    const row = (name: string) => within(card('comparison')).getByText(name).closest('tr')
    expect(row('Success Rate')).toHaveTextContent('Success Rate98.0%—')
    expect(row('Error Rate')).toHaveTextContent('Error Rate2.0%—')
    fireEvent.click(opener('comparison'))
    expect(lineOf('comparison')).toBe('m0, m1')
  })

  it('that could not be read says so, and the models can still be changed', () => {
    reads.current = { ...reads.current, comparison: { isError: true } }
    render(<AnalyticsCosts days={30} />)
    choose([{ model_id: 'vendor/m0', provider: 'a' }])
    expect(within(card('comparison')).getByRole('alert')).toHaveTextContent('The comparison did not load')
    expect(screen.getByRole('button', { name: 'Change models' })).toBeInTheDocument()
  })
})

describe('the OpenRouter card', () => {
  it('says its balance is now, whatever the range', () => {
    render(<AnalyticsCosts days={90} />)
    fireEvent.click(opener('openrouter'))
    expect(card('openrouter')).toHaveTextContent('The time range above does not change these')
    expect(screen.getByText('Remaining balance now').previousSibling).toHaveTextContent('$40.00')
    expect(screen.queryByRole('button', { name: 'Sync Activity' })).toBeNull()
  })

  it('is not drawn where no key is set up, and says so when the balance could not be read', () => {
    reads.current = { ...reads.current, credits: { data: null } }
    render(<AnalyticsCosts days={30} />)
    expect(screen.queryByTestId('costs-openrouter')).toBeNull()
    cleanup()
    reads.current = { ...reads.current, credits: { isError: true } }
    render(<AnalyticsCosts days={30} />)
    expect(within(card('openrouter')).getByRole('alert')).toHaveTextContent('The OpenRouter balance did not load')
  })

  it('keeps Sync Activity a super admin button', () => {
    role.isSuperAdmin = true
    render(<AnalyticsCosts days={30} />)
    fireEvent.click(opener('openrouter'))
    expect(screen.getByRole('button', { name: 'Sync Activity' })).toBeInTheDocument()
  })
})
