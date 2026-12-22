'use client'

import { Activity, RefreshCw, AlertTriangle, Users, ListTodo } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { PageHeader } from '@/components/shared/page-header'
import type { StatItem } from '@/components/shared/stats-bar'
import { useCommandCenterSection } from '@/components/command-center/use-command-center-address'
import { useCommandCenterPeriod } from '@/components/command-center/use-command-center-period'
import { usePageRefresh } from '@/components/command-center/use-page-refresh'
import { ViewerNotice } from '@/components/command-center/viewer-notice'
import { useSubEntriesDrawn } from '@/components/theme-host/use-sub-entries-drawn'
import { useActivityStats, type ActivityStats } from '@/hooks/use-activity-api'
import { PERIOD_OPTIONS } from '@/components/command-center/period-select'
import { COMMAND_CENTER_NAME, COMMAND_CENTER_SECTION_LABELS } from '@/lib/command-center/sections'
import { isCommandCenterPeriod, periodShownOn, type CommandCenterPeriod } from '@/lib/command-center/period'
import { cn } from '@/lib/utils'
import { ClassicNumbers } from './classic-numbers'
import { ClassicSectionBody } from './classic-section-body'
import { ClassicSectionRow } from './classic-section-row'
import { useClassicVitals } from './use-classic-vitals'

/** PRD-292 §4.7 (US-205): a number whose read failed is a dash in the muted tone, never a 0 in a healthy colour. */
export const NOT_LOADED_VALUE = '—'
const MUTED_ICON = 'text-muted-foreground'

export const CLASSIC_LEDE = 'What your workforce is running right now, what cleared, and what needs your eyes.'

interface StatsRead {
  readonly data?: ActivityStats
  readonly isError?: boolean
}

/** The four workforce cards. A failed read shows each as a muted dash (PRD-292 §4.7, US-205). */
export function workforceStats({ data, isError }: StatsRead): StatItem[] {
  const failed = isError === true && !data
  const value = (n: number | undefined): string | number => (failed ? NOT_LOADED_VALUE : n ?? 0)
  const tone = (healthy: string) => (failed ? MUTED_ICON : healthy)
  return [
    { label: 'Working Now', value: value(data?.working_now), icon: Activity, iconColor: tone('text-[hsl(var(--info))]'), globalIconKey: 'global_activity' },
    { label: 'Agents Active', value: value(data?.agents_active), icon: Users, iconColor: tone('text-[hsl(var(--agent))]') },
    { label: 'Tickets in Queue', value: value(data?.tasks_in_queue), icon: ListTodo, iconColor: tone('text-[hsl(var(--info))]') },
    { label: 'Needs Attention', value: value(data?.needs_attention), icon: AlertTriangle, iconColor: tone('text-destructive') },
  ]
}

/** The period, drawn only on the sections it changes (PRD-292 §4.9). It is the address's (`?period=`). */
function ClassicPeriodSelect({ value, onChange }: { value: CommandCenterPeriod; onChange: (next: CommandCenterPeriod) => void }) {
  const choose = (next: string) => {
    if (isCommandCenterPeriod(next)) onChange(next)
  }
  return (
    <Select value={value} onValueChange={choose}>
      <SelectTrigger className="w-28 bg-secondary/50 min-h-[44px] sm:min-h-0" aria-label="Period">
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        {PERIOD_OPTIONS.map((opt) => (
          <SelectItem key={opt.value} value={opt.value}>
            {opt.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}

/** Refresh: refetches every read on the page, shows it is working, then says when (PRD-292 §4.7, US-203). */
function ClassicRefresh() {
  const { refresh, refreshing, updated } = usePageRefresh()
  return (
    <>
      {updated && (
        <span className="self-center text-xs text-muted-foreground" role="status">
          {updated}
        </span>
      )}
      <Button
        variant="outline"
        size="sm"
        className="min-h-[44px] sm:min-h-0"
        onClick={() => void refresh()}
        disabled={refreshing}
        aria-busy={refreshing}
        aria-label="Refresh"
      >
        <RefreshCw className={cn('w-4 h-4 sm:mr-2', refreshing && 'animate-spin')} />
        <span className="hidden sm:inline">Refresh</span>
      </Button>
    </>
  )
}

/**
 * The Classic Command Center (`/command-center` and `/command-center/<section>`). PRD-292 §4.1 (US-103, D1): the
 * same seven sections as Studio's shell, read from the address (lib/command-center/sections.ts), so moving between
 * them is navigation. Classic's Feed and History tabs gave way to Activity (classic-section-body.tsx). §4.3 (US-105):
 * the row of sections is drawn only where the chrome on screen does not draw the menu's sub-entries; where it is
 * drawn, each section is a link to its address. Wave 2: the period is the address's and its select is drawn only on
 * Summary and Activity (§4.9); Refresh refetches the page's reads (§4.7); a viewer is told the page is read-only
 * (§4.10).
 */
export function ActivityPage() {
  const section = useCommandCenterSection()
  const rowShown = !useSubEntriesDrawn()
  const { period, setPeriod } = useCommandCenterPeriod()
  const liveStats = useActivityStats(period)
  const vitals = useClassicVitals()

  return (
    <div className="space-y-4 sm:space-y-6">
      <div>
        <PageHeader
          title={COMMAND_CENTER_SECTION_LABELS[section]}
          titleAccent=""
          eyebrow={COMMAND_CENTER_NAME}
          lede={CLASSIC_LEDE}
          actions={
            <>
              {periodShownOn(section) && <ClassicPeriodSelect value={period} onChange={setPeriod} />}
              <ClassicRefresh />
            </>
          }
        />
        <ViewerNotice />
      </div>

      <ClassicNumbers workforce={workforceStats(liveStats)} vitals={vitals} period={period} />

      <div className="space-y-6">
        {rowShown && <ClassicSectionRow current={section} period={period} />}
        <ClassicSectionBody section={section} period={period} />
      </div>
    </div>
  )
}
