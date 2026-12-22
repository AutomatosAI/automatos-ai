'use client'

/**
 * SummaryTab — Studio shell around the existing CommandCentreDashboard
 * widget grid.
 *
 * The user wants widgets to be flexible/resizable (drag-to-reorder, size
 * override 1/3 / 1/2 / 2/3 / full, show/hide via Customize, persisted to
 * localStorage). All of that already exists in CommandCentreDashboard;
 * rebuilding it would duplicate work and lose the customization state
 * users have already saved.
 *
 * Widget bodies were token-swept in Sprint 0.5 so they inherit the
 * Studio cream / olive / navy palette via the .studio scope.
 */

import dynamic from 'next/dynamic'
// PRD-268 US-W01a: Auto's Read (components/activity/autos-read), then the Suggested list.
import { CommandCenterRead as AutosRead } from '@/components/proactive/command-center-read'

const CommandCentreDashboard = dynamic(
  () =>
    import('@/components/activity/widgets/command-centre-dashboard').then(
      (m) => m.CommandCentreDashboard,
    ),
  { ssr: false, loading: () => <SummarySkeleton /> },
)

function SummarySkeleton() {
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-4">
        <div className="h-[320px] rounded-xl border border-border bg-card animate-pulse" />
        <div className="h-[320px] rounded-xl border border-border bg-card animate-pulse" />
      </div>
      <div className="h-[280px] rounded-xl border border-border bg-card animate-pulse" />
    </div>
  )
}

/**
 * PRD-292 §4.7 (US-204): each widget's "View all" is a link to the section it names, built from the section
 * addresses (Activity → Activity, Board at a glance → Board, Schedule → Calendar), so Summary passes no handlers.
 */
export function SummaryTab({ period = '1d' }: { period?: string } = {}) {
  return (
    <div className="space-y-4">
      <AutosRead period={period} />
      <CommandCentreDashboard period={period} />
    </div>
  )
}
