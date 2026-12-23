import type { useCostAnalyticsUnified, useCostProjections, useDailyCostByModel } from '@/hooks/use-unified-analytics'

/** What LLM & Costs has read for the period: the totals, and the spend by provider, lane, model and agent. */
export type CostData = NonNullable<ReturnType<typeof useCostAnalyticsUnified>['data']>
export type DailyCostRead = ReturnType<typeof useDailyCostByModel>
export type DailyCost = NonNullable<DailyCostRead['data']>
export type ProjectionRead = ReturnType<typeof useCostProjections>
export type Projection = NonNullable<ProjectionRead['data']>
