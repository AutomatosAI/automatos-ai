'use client'

/**
 * PRD-287 §4.4 (US-303) — the models the cost comparison in Analytics compares: the several-at-once
 * form, up to four, in place of the dropdown of the added list. Each chosen route goes to
 * `GET /api/analytics/llm/comparison` as `model@provider`, the route key the server reads
 * (`ROUTE_KEY_SEPARATOR` in orchestrator/api/llm_analytics.py), so a model is compared on the
 * provider that serves it.
 *
 * PRD-315 6.6: the form holds the whole catalogue, so it opens in a dialog. The choice is a draft until the button
 * under it is pressed; closing the dialog any other way changes nothing. The catalogue is read when it opens.
 */
import { useMemo, useState } from 'react'
import { GitCompare } from 'lucide-react'

import { ModelMultiPicker } from '@/components/models/model-multi-picker'
import type { ModelRoute } from '@/components/models/model-types'
import { OUTLINE_BUTTON, PART_BUTTON } from '@/components/shared/fold/chips'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from '@/components/ui/dialog'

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

export type ComparedRoutes = ReturnType<typeof useComparedRoutes>

interface ModelComparisonPickerProps {
  routes: readonly ModelRoute[]
  onChange: (routes: ModelRoute[]) => void
}

/** The button that opens the catalogue, and the dialog it opens. */
export function ModelComparisonPicker({ routes, onChange }: ModelComparisonPickerProps) {
  const [draft, setDraft] = useState<ModelRoute[] | null>(null)
  const close = () => setDraft(null)
  const apply = () => {
    if (draft) onChange(draft)
    close()
  }
  return (
    <Dialog open={draft !== null} onOpenChange={(open) => (open ? setDraft([...routes]) : close())}>
      <DialogTrigger asChild>
        <Button type="button" variant="outline" className={OUTLINE_BUTTON}>
          <GitCompare className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
          {routes.length === 0 ? 'Choose models' : 'Change models'}
        </Button>
      </DialogTrigger>
      <DialogContent size="md" data-testid="comparison-dialog">
        <DialogHeader>
          <DialogTitle>{COMPARISON_LABEL}</DialogTitle>
          <DialogDescription>Search the catalogue and tick up to {COMPARISON_MAX}.</DialogDescription>
        </DialogHeader>
        {draft && <ModelMultiPicker label={COMPARISON_LABEL} purpose="list" max={COMPARISON_MAX} value={draft} onChange={setDraft} />}
        <DialogFooter className="gap-2">
          <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={close}>Cancel</Button>
          <Button type="button" className={PART_BUTTON} disabled={routes.length === 0 && draft?.length === 0} onClick={apply}>
            {routes.length > 0 && draft?.length === 0 ? 'Clear the comparison' : 'Compare'}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
