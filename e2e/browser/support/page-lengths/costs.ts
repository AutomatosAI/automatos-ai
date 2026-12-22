import type { Page } from '@playwright/test'
import { answerRead, type JsonObject } from './answers'
import { cycle, hoursFromNow, many, SAMPLE_AGENTS } from './sample'

// PRD-315 fix 6.6: a month of spend for Analytics > LLM & Costs: 24 models from four providers, 12 lanes, 40 agents
// and a prepaid balance. Every figure and every name is invented.

const LLM = '/api/analytics/llm'
const DAYS = 30
const MODELS = 24
const TOKENS_IN = 40_000
const TOKENS_OUT = 9_000
const PROVIDERS = [
  { provider: 'openai', provider_label: 'OpenAI' }, { provider: 'anthropic', provider_label: 'Anthropic' },
  { provider: 'openrouter', provider_label: 'OpenRouter' }, { provider: 'google', provider_label: 'Google' },
] as const
/** `request_type`s the page has a name for (LANE_LABELS, frontend/lib/analytics-usage.ts). */
const LANES = [
  'chat', 'board_task', 'mission', 'heartbeat', 'scheduled_task', 'session', 'embedding', 'rerank', 'media', 'recipe',
  'watch', 'digest',
] as const

interface Route {
  readonly key: string
  readonly model_id: string
  readonly provider: string
  readonly provider_label: string
}

const ROUTES: readonly Route[] = many(MODELS, (index) => {
  const provider = cycle(PROVIDERS, index)
  const model = `model-${index + 1}`
  return { key: `${model}@${provider.provider}`, model_id: model, ...provider }
})

/** The first of a list cost the most. */
function costAt(index: number): number {
  return Number((24 / (index + 1)).toFixed(2))
}

/** `UsageGroup` (frontend/lib/analytics-usage.ts). */
function spent(key: string, index: number, more: JsonObject = {}): JsonObject {
  return {
    key, request_count: 900 - index, input_tokens: TOKENS_IN, output_tokens: TOKENS_OUT, total_tokens: TOKENS_IN + TOKENS_OUT,
    total_cost: costAt(index), error_count: index % 4, avg_latency_ms: 1200 + index, billing: 'metered', ...more,
  }
}

const GROUPS: Readonly<Record<string, readonly JsonObject[]>> = {
  route: ROUTES.map((route, index) => spent(route.key, index, { ...route })),
  provider: PROVIDERS.map((provider, index) => spent(provider.provider, index, { ...provider })),
  agent: SAMPLE_AGENTS.map((agent, index) => spent(String(agent.id), index, { label: agent.name })),
  request_type: LANES.map((lane, index) => spent(lane, index)),
}

function usage(url: URL): readonly JsonObject[] {
  return GROUPS[url.searchParams.get('group_by') ?? ''] ?? []
}

/** The day, as the backend writes one, the oldest first. */
function day(index: number): string {
  return hoursFromNow(-24 * (DAYS - index)).slice(0, 10)
}

const TOTAL_COST = 96.4

const SUMMARY = {
  total_cost: TOTAL_COST, total_tokens: 18_200_000, total_requests: 21_000, error_rate: 0.01, avg_latency_ms: 1300,
  by_provider: PROVIDERS.map((provider, index) => ({
    ...provider, label: provider.provider_label, billing: 'metered', kind: 'direct', request_count: 900, total_tokens: 49_000,
    total_cost: costAt(index),
  })),
  cost_trend: many(DAYS, (index) => ({ date: day(index), cost: 2 + (index % 5) / 2 })),
}

const DAILY = {
  models: ROUTES.map((route) => route.key),
  routes: ROUTES.map((route, index) => ({
    ...route, billing: 'metered', label: `${route.model_id} · ${route.provider_label}`, total_cost: costAt(index),
    total_tokens: 49_000, request_count: 900,
  })),
  series: many(DAYS, (index) => ({
    date: day(index),
    ...Object.fromEntries(ROUTES.map((route, place) => [route.key, Number((costAt(place) / DAYS + (index % 5) / 20).toFixed(3))])),
  })),
}

const PROJECTIONS = {
  current_period_cost: TOTAL_COST, daily_average: 3.21, projected_monthly: 96.4, change_percent: 12.5,
  projected_by_model: ROUTES.map((route, index) => ({
    ...route, label: route.model_id, billing: 'metered', projected_monthly_cost: costAt(index), current_period_cost: costAt(index),
    current_period_tokens: 49_000,
  })),
  projected_by_provider: [],
}

/** `FinishedWorkCost` (frontend/hooks/use-work-cost.ts). */
function finished(count: number, each: number): JsonObject {
  return { finished: count, finished_on_plan: 0, ended_cost_usd: Number((count * each).toFixed(2)), cost_per_finished_usd: each }
}

/** `WorkCostData`: the outcomes add up to the page's total. */
const WORK_COST = {
  period: '30d', total_cost_usd: TOTAL_COST, tasks: finished(60, 0.42), missions: finished(12, 1.9), playbook_runs: finished(48, 0.35),
  failed_cost_usd: 6.4, failed_tokens: 900_000, wasted_spend_pct: 6.6,
  outcomes: [
    { outcome: 'finished', pieces: 120, cost_usd: 64.8, tokens: 12_000_000, plan_tokens: 0 },
    { outcome: 'failed', pieces: 9, cost_usd: 6.4, tokens: 900_000, plan_tokens: 0 },
    { outcome: 'other', pieces: null, cost_usd: 25.2, tokens: 5_300_000, plan_tokens: 0 },
  ],
  playbooks: many(10, (index) => ({
    recipe_id: index + 1, name: `Playbook ${index + 1}`, runs: 5, success_runs: 4, failed_runs: 1, plan_runs: 0,
    total_cost_usd: costAt(index), cost_per_success_usd: Number((costAt(index) / 4).toFixed(4)), failed_cost_usd: 0.4,
    failed_plan_runs: 0, tokens: 90_000,
  })),
  playbooks_total: 12,
}

const CREDITS = { total_credits: 100, total_usage: 41 }
const KEY_USE = { limit: null, limit_remaining: null, usage_daily: 0.4, usage_weekly: 2.9, usage_monthly: 11.2, is_free_tier: false, rate_limit: {} }

export async function answerCosts(page: Page): Promise<void> {
  await answerRead(page, `${LLM}/summary`, SUMMARY)
  await answerRead(page, `${LLM}/usage`, usage)
  await answerRead(page, `${LLM}/costs/daily-by-model`, DAILY)
  await answerRead(page, `${LLM}/projections`, PROJECTIONS)
  await answerRead(page, '/api/kpi/roi-summary', WORK_COST)
  await answerRead(page, `${LLM}/openrouter/credits`, CREDITS)
  await answerRead(page, `${LLM}/openrouter/key-info`, KEY_USE)
}
