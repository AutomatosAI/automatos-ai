'use client'

import { useState } from 'react'
import { Activity, RefreshCw, AlertTriangle, Users, ListTodo } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { PageHeader } from '@/components/shared/page-header'
import { StatsBar } from '@/components/shared/stats-bar'
import type { StatItem } from '@/components/shared/stats-bar'
import { useCommandCenterSection } from '@/components/command-center/use-command-center-address'
import { useSubEntriesDrawn } from '@/components/theme-host/use-sub-entries-drawn'
import { useActivityStats } from '@/hooks/use-activity-api'
import { ClassicSectionBody } from './classic-section-body'
import { ClassicSectionRow } from './classic-section-row'
import { useClassicVitals } from './use-classic-vitals'

const PERIOD_OPTIONS = [
  { value: '1d', label: '1 Day' },
  { value: '7d', label: '7 Days' },
  { value: '30d', label: '30 Days' },
  { value: '90d', label: '90 Days' },
]

/**
 * The Classic Command Center (`/command-center` and `/command-center/<section>`). PRD-292 §4.1 (US-103, D1): the
 * same seven sections as Studio's shell, read from the address (lib/command-center/sections.ts), so moving between
 * them is navigation. Classic's Feed and History tabs gave way to Activity (classic-section-body.tsx). §4.3 (US-105):
 * the row of sections is drawn only where the chrome on screen does not draw the menu's sub-entries; where it is
 * drawn, each section is a link to its address.
 */
export function ActivityPage() {
  const section = useCommandCenterSection()
  const rowShown = !useSubEntriesDrawn()
  const [period, setPeriod] = useState('1d')
  const { data: liveStats } = useActivityStats(period)
  const vitals = useClassicVitals()

  const stats: StatItem[] = [
    { label: 'Working Now', value: liveStats?.working_now ?? 0, icon: Activity, iconColor: 'text-[hsl(var(--info))]', globalIconKey: 'global_activity' },
    { label: 'Agents Active', value: liveStats?.agents_active ?? 0, icon: Users, iconColor: 'text-[hsl(var(--agent))]' },
    { label: 'Tasks in Queue', value: liveStats?.tasks_in_queue ?? 0, icon: ListTodo, iconColor: 'text-[hsl(var(--info))]' },
    { label: 'Needs Attention', value: liveStats?.needs_attention ?? 0, icon: AlertTriangle, iconColor: 'text-destructive' },
  ]

  return (
    <div className="space-y-4 sm:space-y-6">
      <div>
        <PageHeader
          title="Command"
          titleAccent="Centre"
          eyebrow="Operations · daily glance"
          lede="What your workforce is running right now, what cleared, and what needs your eyes. Everything streams live; replay any window to the second."
          actions={
            <>
              <Select value={period} onValueChange={setPeriod}>
                <SelectTrigger className="w-28 bg-secondary/50 min-h-[44px] sm:min-h-0">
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

              <Button variant="outline" size="sm" className="min-h-[44px] sm:min-h-0">
                <RefreshCw className="w-4 h-4 mr-2" />
                <span className="hidden sm:inline">Refresh</span>
              </Button>
            </>
          }
        />
      </div>

      <div>
        <StatsBar stats={stats} className="grid gap-3 md:gap-4" />
      </div>

      <div>
        <StatsBar stats={vitals} glow={false} className="grid gap-3 md:gap-4 lg:grid-cols-5" />
      </div>

      <div className="space-y-6">
        {rowShown && <ClassicSectionRow current={section} />}
        <ClassicSectionBody section={section} period={period} />
      </div>
    </div>
  )
}
