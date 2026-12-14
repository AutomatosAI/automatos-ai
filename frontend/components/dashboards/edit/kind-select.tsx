'use client'

/**
 * PRD-300, more chart kinds (14 Dec 2026) — the kind chooser on a chart's edit frame, in place of the row of kind
 * chips (fifteen chips do not fit a frame). The app's select (components/ui/select.tsx) at the frame's chip height,
 * its kinds in four groups (Bars; Lines and areas; Parts of a whole; Spread and pattern), each kind in the frame's
 * words. Its width is fixed at `KIND_SELECT_PX`, the room ./in-place-model.ts counts for it, so the frame's band takes
 * the lines it says.
 *
 * Every kind stays offered: a kind the chart's data does not fit is refused by Data's edit
 * (lib/dashboards/chart-edit.ts) with the sentence that says why, shown on the part as every refusal is.
 */
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { CHART_KIND_GROUPS, isChartKind } from '@/lib/a2ui/chart-kinds'
import type { ChartKind } from '@/lib/a2ui/limits'
import { CHART_KIND_WORDS } from '@/lib/dashboards/labels'
import { CHART_KIND_GROUP_WORDS } from '@/lib/dashboards/labels-charts'
import { partKinds } from '@/lib/dashboards/labels-in-place'

import { KIND_SELECT_PX } from './in-place-model'

const TRIGGER =
  'h-6 gap-1 rounded-md border-border/50 bg-background/80 px-1.5 py-0 text-[10px] font-medium text-foreground focus:ring-offset-0 [&>svg]:h-3 [&>svg]:w-3'

export interface KindSelectProps {
  readonly name: string
  readonly value: ChartKind
  readonly onPick: (kind: ChartKind) => void
}

export function KindSelect({ name, value, onPick }: KindSelectProps) {
  const pick = (next: string) => {
    if (isChartKind(next) && next !== value) onPick(next)
  }
  return (
    <div role="group" aria-label={partKinds(name)} className="flex-none" style={{ width: KIND_SELECT_PX }}>
      <Select value={value} onValueChange={pick}>
        <SelectTrigger aria-label={partKinds(name)} className={TRIGGER}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {CHART_KIND_GROUPS.map((group) => (
            <SelectGroup key={group.key}>
              <SelectLabel className="pl-2 text-[11px] font-semibold text-muted-foreground">{CHART_KIND_GROUP_WORDS[group.key]}</SelectLabel>
              {group.kinds.map((kind) => (
                <SelectItem key={kind} value={kind} className="text-xs">
                  {CHART_KIND_WORDS[kind]}
                </SelectItem>
              ))}
            </SelectGroup>
          ))}
        </SelectContent>
      </Select>
    </div>
  )
}
