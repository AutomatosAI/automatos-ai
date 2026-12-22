'use client'

/**
 * PRD-300, more chart kinds (14 Dec 2026) — the new options of a tile in its "More" (./part-fields.tsx):
 * - a figure against its target: how its share is drawn, a bar or a ring, chosen per tile (`setProgressRing`);
 * - a figure: its trend line, shown or hidden (`setStatTrend`), where its own source gives a trend. Where it gives
 *   none, a line says Auto adds one: a tile's source is not changed by hand.
 * Every change is one of Data's edits (lib/dashboards/chart-edit.ts); a refusal is said in "More".
 */
import { hasTrendFeed, setProgressRing, setStatTrend } from '@/lib/dashboards/chart-edit'
import { RING_FIELD, RING_WORDS, TREND_ASK_AUTO, TREND_FIELD, TREND_WORDS } from '@/lib/dashboards/labels-charts'
import type { PageComponent, PageMessage } from '@/lib/dashboards/types'

import { Field, Segmented } from './field-controls'
import type { Edit } from './use-dashboard-editor'

export interface ChartFieldsProps {
  readonly message: PageMessage
  readonly component: PageComponent
  readonly apply: (edit: Edit) => void
}

function TrendField({ message, component, apply }: ChartFieldsProps) {
  const id = component.id
  if (!hasTrendFeed(message, component)) {
    return (
      <Field label={TREND_FIELD}>
        <p className="font-mono text-[10.5px] leading-normal text-muted-foreground" data-testid="trend-ask-auto">{TREND_ASK_AUTO}</p>
      </Field>
    )
  }
  return (
    <Segmented label={TREND_FIELD} value={component.trend === undefined ? 'hidden' : 'shown'} choices={TREND_WORDS}
      onPick={(shown) => apply((doc) => setStatTrend(doc, id, shown === 'shown'))} />
  )
}

export function ChartFields(props: ChartFieldsProps) {
  const { component, apply } = props
  const id = component.id
  if (component.component === 'Stat') return <TrendField {...props} />
  if (component.component !== 'Progress') return null
  return (
    <Segmented label={RING_FIELD} value={component.ring === true ? 'ring' : 'bar'} choices={RING_WORDS}
      onPick={(drawn) => apply((doc) => setProgressRing(doc, id, drawn === 'ring'))} />
  )
}
