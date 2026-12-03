'use client'

/**
 * PRD-287 §4.4 (US-303) — the models the cost comparison in Analytics compares: the several-at-once
 * form, up to four, in place of the dropdown of the added list. Each chosen route goes to
 * `GET /api/analytics/llm/comparison` as `model@provider`, the route key the server reads
 * (`ROUTE_KEY_SEPARATOR` in orchestrator/api/llm_analytics.py), so a model is compared on the
 * provider that serves it.
 */
import { useMemo, useState } from 'react'

import { ModelMultiPicker } from '@/components/models/model-multi-picker'
import type { ModelRoute } from '@/components/models/model-types'

/** The comparison takes at most four (the server refuses more). */
export const COMPARISON_MAX = 4
export const COMPARISON_LABEL = 'Models to compare'

const ROUTE_KEY_SEPARATOR = '@'

/** A route as the comparison names it: `model@provider`. */
export function comparisonKey(route: ModelRoute): string {
  return `${route.model_id}${ROUTE_KEY_SEPARATOR}${route.provider}`
}

/** The routes chosen for the comparison, and their keys for the read. */
export function useComparedRoutes() {
  const [routes, setRoutes] = useState<ModelRoute[]>([])
  const modelIds = useMemo(() => routes.map(comparisonKey), [routes])
  return { routes, setRoutes, modelIds }
}

interface ModelComparisonPickerProps {
  routes: readonly ModelRoute[]
  onChange: (routes: ModelRoute[]) => void
}

export function ModelComparisonPicker({ routes, onChange }: ModelComparisonPickerProps) {
  return <ModelMultiPicker label={COMPARISON_LABEL} purpose="list" max={COMPARISON_MAX} value={routes} onChange={onChange} />
}
