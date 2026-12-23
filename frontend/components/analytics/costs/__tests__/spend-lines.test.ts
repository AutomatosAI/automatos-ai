/** PRD-315 6.6: the one line each closed block of LLM & Costs says. */
import { describe, expect, it } from 'vitest'

import type { WorkCostData, WorkSpend } from '@/hooks/use-work-cost'
import type { CostData, Projection } from '../cost-data'
import { balanceLine, comparisonLine, modelsLine, NO_CALLS, NO_WORK, PICK_MODELS, projectionLine, spendLine, totalLine, workLine } from '../spend-lines'

const summary = (totalCost: number, totalTokens: number) => ({ totalCost, totalTokens }) as CostData['summary']
const models = (rows: Array<{ model: string; totalCost: number }>) => (
  rows.map((row) => ({ ...row, inputTokens: 900_000, outputTokens: 100_000 })) as CostData['byModel']
)
const work = (total: number, failed: number, tokens: number) => ({
  total_cost_usd: total, failed_cost_usd: failed, outcomes: [{ outcome: 'finished', cost_usd: total, tokens } as WorkSpend],
}) as WorkCostData
const projection = (change: number | null) => ({ projected_monthly: 14.9, change_percent: change }) as Projection

describe('the line of a closed block', () => {
  it('is its total, and how many it is spread over', () => {
    expect(spendLine([{ cost: 40, tokens: 1 }, { cost: 2.1, tokens: 1 }], 'provider')).toBe('$42.10 on 2 providers')
    expect(spendLine([{ cost: 42.1, tokens: 1 }], 'agent')).toBe('$42.10 on 1 agent')
  })

  it('is the tokens where a plan or a free tier paid, never "$0.00" for work that was done', () => {
    expect(spendLine([{ cost: 0, tokens: 1_200_000 }], 'agent')).toBe('1.2M tokens on 1 agent')
  })

  it('says what all the work cost, and how much of it failed', () => {
    expect(workLine(work(6.85, 0.4, 9000))).toBe('$6.85 in all, $0.40 of it on work that failed')
    expect(workLine(work(6.85, 0, 9000))).toBe('$6.85 in all')
    expect(workLine(work(0, 0, 9000))).toBe('9.0K tokens in all')
    expect(workLine(work(0, 0, 0))).toBe(NO_WORK)
  })

  it('says so when nothing was called', () => {
    expect(spendLine([], 'lane')).toBe(NO_CALLS)
    expect(modelsLine([])).toBe(NO_CALLS)
  })

  it('counts a model called through two providers once', () => {
    const rows = models([{ model: 'vendor/one', totalCost: 40 }, { model: 'vendor/one', totalCost: 2 }, { model: 'two', totalCost: 0.1 }])
    expect(modelsLine(rows)).toBe('$42.10 and 3.0M tokens on 2 models')
  })

  it('names the period of the total over the trend', () => {
    expect(totalLine(summary(42.1, 9), 30)).toBe('$42.10 in the last 30 days')
    expect(totalLine(summary(0, 0), 1)).toBe('$0.00 in the last 24 hours')
  })

  it.each([
    [-71.52, '$14.90 a month at this rate, down 71.5% on the period before'],
    [12, '$14.90 a month at this rate, up 12.0% on the period before'],
    [0, '$14.90 a month at this rate'],
    [null, '$14.90 a month at this rate'],
  ])('says a month at this rate, with a change of %s', (change, words) => {
    expect(projectionLine(projection(change))).toBe(words)
  })

  it('names the models being compared, or says what the block is for', () => {
    expect(comparisonLine([])).toBe(PICK_MODELS)
    expect(comparisonLine([{ model_id: 'vendor/one', provider: 'a' }, { model_id: 'two', provider: 'b' }])).toBe('one, two')
  })

  it('says a balance is now, and what a key with no credits used', () => {
    expect(balanceLine({ total_credits: 50, total_usage: 10 }, 4)).toBe('$40.00 left now, 20% used')
    expect(balanceLine({ total_credits: 0, total_usage: 0 }, 4)).toBe('$4.00 used this month')
    expect(balanceLine({ total_credits: 0, total_usage: 0 }, undefined)).toBe('No prepaid credits on this key')
  })
})
