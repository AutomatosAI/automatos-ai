'use client'

/**
 * CommandCenterShell — page frame for the Studio /command-center route.
 *
 * Layout (top to bottom):
 *   1. Editorial top: eyebrow + h1 + sub + actions cluster
 *   2. StatsStrip (auto-swaps to prose when everything's zero)
 *   3. The row of the seven sections (Summary · Board · Calendar · Activity ·
 *      Watchlist · Questions · Governance), drawn only where the chrome on screen
 *      does not draw the menu's sub-entries
 *   4. The section's body
 *
 * PRD-252 R8: the page scrolls as one. The head and the stats scroll away, the
 * row sticks at the top, and the row with the body (`.cc-work`) is at least the
 * visible height, so a work surface can take the whole screen. Board and
 * Calendar fill it exactly and keep their own inner scroll; the other sections
 * grow with their content under the stuck row (globals.css).
 *
 * PRD-292 §4.1 (US-103): the section on screen comes from the address
 * (`/command-center` is Summary, `/command-center/<section>` the others;
 * lib/command-center/sections.ts), so moving between sections is navigation.
 * §4.3 (US-105): where the menu draws the sections as sub-entries, the page
 * draws no row of its own; where it draws one (an installed theme whose frame
 * predates SDK 1.8.0), each section is a link to its address. The row's counts
 * are the sections that ask for action (use-section-counts.ts); the lede's
 * "need your eyes" is the Needs-you number, the one Summary's count shows.
 */

import { useEffect, useState } from 'react'
import Link from 'next/link'
import { useRouter } from 'next/navigation'
import { RotateCw } from 'lucide-react'

import { useTabStripScroll } from '@/hooks/use-tab-strip-scroll'
import { useActivityStats } from '@/hooks/use-activity-api'
import { useBoardEventStream } from '@/hooks/use-board-event-stream'
import { useNeedsYou } from '@/hooks/use-needs-you'
import { useSubEntriesDrawn } from '@/components/theme-host/use-sub-entries-drawn'
import {
  COMMAND_CENTER_SECTIONS,
  COMMAND_CENTER_SECTION_LABELS,
  sectionHref,
  type CommandCenterSection,
} from '@/lib/command-center/sections'

import { SetupChecklistCard } from '@/components/onboarding/setup-checklist-card'

import { StatsStrip } from './stats-strip'
import { PeriodSelect, type Period } from './period-select'
import { IsItWorkingStrip } from './is-it-working-strip'
import { SummaryTab } from './summary-tab'
import { BoardTab } from './board-tab'
import { CalendarTab } from './calendar-tab'
import { ActivityTab } from './activity-tab'
import { WatchlistTab } from './watchlist-tab'
import { GovernanceTab } from './governance-tab'
import { QuestionsTab } from './questions-tab'
import { useCommandCenterSection } from './use-command-center-address'
import { useSectionCounts } from './use-section-counts'

/** The row's name for a screen reader. */
const SECTIONS_LABEL = 'Command Center sections'
// PRD-252 R8: the work surfaces that take the whole height under the row.
const FILL_SECTIONS = new Set<CommandCenterSection>(['board', 'calendar'])

function todayDateline(): string {
  const now = new Date()
  const date = now.toLocaleDateString('en-GB', {
    weekday: 'short',
    day: 'numeric',
    month: 'short',
  })
  const time = now.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })
  const tz =
    Intl.DateTimeFormat().resolvedOptions().timeZone.split('/').pop() ?? ''
  return `${date} · ${time} ${tz}`
}

/**
 * The row of the seven sections, each a link to its address, with the counts of the sections that ask for action.
 * Seven are wider than a phone, so the current one is scrolled into view on a compact viewport (PRD-246 US-002).
 */
function SectionRow({ current }: { current: CommandCenterSection }) {
  const counts = useSectionCounts()
  const tabStrip = useTabStripScroll(current)
  return (
    <nav className="cc-tabs" aria-label={SECTIONS_LABEL} ref={tabStrip}>
      {COMMAND_CENTER_SECTIONS.map((section) => {
        const isActive = section === current
        const count = counts[section] ?? 0
        return (
          <Link
            key={section}
            href={sectionHref(section)}
            scroll={false}
            className={`cc-tab${isActive ? ' active' : ''}`}
            aria-current={isActive ? 'page' : undefined}
          >
            <span>{COMMAND_CENTER_SECTION_LABELS[section]}</span>
            {count > 0 && <span className="cc-tab-ct">{count}</span>}
          </Link>
        )
      })}
    </nav>
  )
}

/** The section's body. */
function SectionBody({ section, period }: { section: CommandCenterSection; period: Period }) {
  switch (section) {
    case 'board':
      return <BoardTab />
    case 'calendar':
      return <CalendarTab />
    case 'activity':
      return <ActivityTab period={period} />
    case 'watchlist':
      return <WatchlistTab />
    case 'questions':
      return <QuestionsTab />
    case 'governance':
      return <GovernanceTab />
    default:
      return <SummaryTab period={period} />
  }
}

export function CommandCenterShell() {
  const router = useRouter()
  const activeSection = useCommandCenterSection()
  const rowShown = !useSubEntriesDrawn()

  // PRD-244 W1: the legacy page's period selector, kept — one period drives
  // the stats, the Summary tab's read and the Activity stream.
  const [period, setPeriod] = useState<Period>('1d')
  const { data: stats } = useActivityStats(period)
  const { data: needsYou } = useNeedsYou()

  // PRD-180 S1 (F090): real-time board push. Subscribes to the LISTEN/NOTIFY
  // SSE and invalidates the board cache on each pushed event — this is what
  // makes "Streaming live" honest (the board no longer polls on an interval).
  useBoardEventStream(true)

  // F219: the clock is the reader's, so it is written after mount. Rendered on
  // the server it carried the server's time and zone, and React logged #418.
  const [dateline, setDateline] = useState('')
  useEffect(() => setDateline(todayDateline()), [])

  const working = stats?.working_now ?? 0
  const attn = needsYou?.total ?? 0
  const isQuiet = working === 0 && attn === 0

  const lede = isQuiet ? (
    <>
      A quiet hour. <span className="num">{stats?.agents_active ?? 0}</span> agents
      working,{' '}
      <span className="num">{stats?.tasks_in_queue ?? 0}</span> in queue. Routines
      keep the lights on while you focus on something else.
    </>
  ) : (
    <>
      <span className="num">{working}</span> agent{working === 1 ? '' : 's'} working,{' '}
      <span className="num">{stats?.tasks_in_queue ?? 0}</span> in queue
      {attn > 0 && (
        <>
          ,{' '}
          <span style={{ color: 'hsl(var(--accent))' }}>
            <span className="num">{attn}</span> need
            {attn === 1 ? 's' : ''} your eyes
          </span>
        </>
      )}
      . Streaming live; switch tabs to drill in.
    </>
  )

  return (
    <div className="cc-page">
      <div className="cc-headrow">
        <div className="cc-head">
          <p className="cc-eyebrow">{dateline ? `Operations · ${dateline}` : 'Operations'}</p>
          <h1 className="cc-h1">Command Center</h1>
          <p className="cc-sub">{lede}</p>
        </div>
        <div className="cc-actions">
          <PeriodSelect value={period} onChange={setPeriod} />
          <button
            type="button"
            className="cc-btn"
            onClick={() => router.refresh()}
            title="Refresh"
          >
            <RotateCw style={{ width: 12, height: 12 }} />
            Refresh
          </button>
        </div>
      </div>

      <StatsStrip />
      <IsItWorkingStrip />

      {/* PRD-222 US-020: the post-setup checklist, dual-surfaced here from the
          same server read-model the chat card reads (self-hides off the
          powerup/completed stages or once dismissed). */}
      <SetupChecklistCard className="my-3" />

      <div className={`cc-work${FILL_SECTIONS.has(activeSection) ? ' fill' : ''}`}>
        {rowShown && <SectionRow current={activeSection} />}

        <div className="cc-body">
          <SectionBody section={activeSection} period={period} />
        </div>
      </div>
    </div>
  )
}
