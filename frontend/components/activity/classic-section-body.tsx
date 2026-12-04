'use client'

import dynamic from 'next/dynamic'
import { useRouter } from 'next/navigation'

// PRD-268 US-W01a: Auto's Read (components/activity/autos-read), then the Suggested list.
import { CommandCenterRead as AutosRead } from '@/components/proactive/command-center-read'
import { CalendarTab } from '@/components/command-center/calendar-tab'
// PRD-244 (two styles): the same section bodies the Studio shell mounts — built
// from the shared primitives, so they render here in the Classic style.
import { WatchlistTab } from '@/components/command-center/watchlist-tab'
import { QuestionsTab } from '@/components/command-center/questions-tab'
import { GovernanceTab } from '@/components/command-center/governance-tab'
import { commandCenterHref, type CommandCenterSection } from '@/lib/command-center/sections'

import { ActivityFeed } from './activity-feed'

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

/** Summary: Auto's read and the widget grid. Its widgets' "View all" opens Board, the Schedule's opens Calendar. */
function ClassicSummary({ period }: { period: string }) {
  const router = useRouter()
  const open = (section: CommandCenterSection) => router.push(commandCenterHref(section), { scroll: false })
  return (
    <div className="space-y-4">
      <AutosRead period={period} />
      <CommandCentreDashboard
        period={period}
        onViewAllActivity={() => open('board')}
        onViewCalendar={() => open('calendar')}
      />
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
