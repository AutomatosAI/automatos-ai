'use client'

import dynamic from 'next/dynamic'

// PRD-268 US-W01a: Auto's Read (components/activity/autos-read), then the Suggested list.
import { CommandCenterRead as AutosRead } from '@/components/proactive/command-center-read'
import type { CommandCenterSection } from '@/lib/command-center/sections'

// Only Auto's Read comes with the page: each section is downloaded when it is opened. /command-center holds both
// styles' pages, so a section imported here directly would be downloaded with Studio's Summary too.
// PRD-244 (two styles): the same section bodies the Studio shell mounts — built
// from the shared primitives, so they render here in the Classic style.
const SectionSkeleton = () => <div className="h-[280px] bg-secondary/20 rounded-xl animate-pulse" />
const CalendarTab = dynamic(
  () => import('@/components/command-center/calendar-tab').then((m) => m.CalendarTab), { loading: SectionSkeleton },
)
const WatchlistTab = dynamic(
  () => import('@/components/command-center/watchlist-tab').then((m) => m.WatchlistTab), { loading: SectionSkeleton },
)
const QuestionsTab = dynamic(
  () => import('@/components/command-center/questions-tab').then((m) => m.QuestionsTab), { loading: SectionSkeleton },
)
const GovernanceTab = dynamic(
  () => import('@/components/command-center/governance-tab').then((m) => m.GovernanceTab), { loading: SectionSkeleton },
)
const ActivityFeed = dynamic(() => import('./activity-feed').then((m) => m.ActivityFeed), { loading: SectionSkeleton })

// Lazy-load SSR-unfriendly components (react-grid-layout, @hello-pangea/dnd)
const CommandCentreDashboard = dynamic(
  () => import('./widgets/command-centre-dashboard').then((m) => m.CommandCentreDashboard),
  { ssr: false, loading: () => <DashboardSkeleton /> }
)

const BoardView = dynamic(
  () => import('./board').then((m) => m.BoardView),
  { ssr: false, loading: () => <BoardSkeleton /> }
)

function DashboardSkeleton() {
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-4">
        <div className="h-[280px] bg-secondary/20 rounded-xl animate-pulse" />
        <div className="h-[280px] bg-secondary/20 rounded-xl animate-pulse" />
      </div>
      <div className="h-[280px] bg-secondary/20 rounded-xl animate-pulse" />
      <div className="h-[220px] bg-secondary/20 rounded-xl animate-pulse" />
    </div>
  )
}

function BoardSkeleton() {
  return (
    <div className="space-y-3">
      <div className="h-8 bg-secondary/20 rounded-lg animate-pulse w-96" />
      <div className="flex gap-2">
        {Array.from({ length: 5 }).map((_, i) => (
          <div key={i} className="flex-1 min-w-[240px] space-y-2">
            <div className="h-6 w-24 bg-secondary/30 rounded animate-pulse" />
            <div className="h-32 bg-secondary/20 rounded-lg animate-pulse" />
            <div className="h-28 bg-secondary/20 rounded-lg animate-pulse" />
          </div>
        ))}
      </div>
    </div>
  )
}

/**
 * Summary: Auto's read and the widget grid. PRD-292 §4.7 (US-204): each widget's "View all" is a link to the section
 * it names, built from the section addresses (Activity's opened Board here).
 */
function ClassicSummary({ period }: { period: string }) {
  return (
    <div className="space-y-4">
      <AutosRead period={period} />
      <CommandCentreDashboard period={period} />
    </div>
  )
}

interface ClassicSectionBodyProps {
  readonly section: CommandCenterSection
  readonly period: string
}

/**
 * PRD-292 §4.1 (US-103) — the body of the section the address names, in the Classic style. Activity is the one
 * stream Classic's Feed drew, with what only its History did folded in (activity-feed.tsx); Board opens the ticket
 * a `?task_id=` link names (BoardView's useTicketDeepLink).
 */
export function ClassicSectionBody({ section, period }: ClassicSectionBodyProps) {
  switch (section) {
    case 'board':
      return <BoardView period={period} />
    case 'calendar':
      return <CalendarTab />
    case 'activity':
      return <ActivityFeed period={period} />
    case 'watchlist':
      return <WatchlistTab />
    case 'questions':
      return <QuestionsTab />
    case 'governance':
      return <GovernanceTab variant="classic" />
    default:
      return <ClassicSummary period={period} />
  }
}
