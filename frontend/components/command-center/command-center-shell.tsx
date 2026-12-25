'use client'

/**
 * CommandCenterShell — page frame for the Studio /command-center route.
 *
 * Layout (top to bottom):
 *   1. Editorial top: eyebrow + h1 + sub + actions cluster
 *   2. The number strips, which fold to one line (CommandCenterNumbers)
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
 *
 * PRD-292 Wave 2: the period is the address's (`?period=`, §4.9) and its select
 * is drawn only on the sections it changes (Summary, Activity); a link in the
 * row keeps it where the target shows it. The two strips are one fold (§4.5,
 * numbers-fold.tsx). Refresh refetches every read on the page (§4.7,
 * use-page-refresh.ts). A viewer is told the page is read-only (§4.10).
 */

import { useEffect, useState } from 'react'
import dynamic from 'next/dynamic'
import Link from 'next/link'
import { RotateCw } from 'lucide-react'

import { useTabStripScroll } from '@/hooks/use-tab-strip-scroll'
import { useBoardEventStream } from '@/hooks/use-board-event-stream'
import { useSubEntriesDrawn } from '@/components/theme-host/use-sub-entries-drawn'
import { periodShownOn, type CommandCenterPeriod } from '@/lib/command-center/period'
import {
  COMMAND_CENTER_SECTIONS,
  COMMAND_CENTER_NAME,
  COMMAND_CENTER_SECTION_LABELS,
  type CommandCenterSection,
} from '@/lib/command-center/sections'

import { SetupChecklistCard } from '@/components/onboarding/setup-checklist-card'

import { CommandCenterLede } from './command-center-lede'
import { CommandCenterNumbers } from './numbers-fold'
import { PeriodSelect } from './period-select'
import { sectionHrefKeepingPeriod } from './period-href'
import { useCommandCenterPeriod } from './use-command-center-period'
import { usePageRefresh } from './use-page-refresh'
import { ViewerNotice } from './viewer-notice'
import { SummaryTab } from './summary-tab'
import { useCommandCenterSection } from './use-command-center-address'
import { useSectionCounts } from './use-section-counts'

// Only Summary comes with the page. Each other section, the board and its drag-and-drop library above all, is
// downloaded when it is opened.
const SectionLoading = () => <div className="cc-panel-empty" role="status">Loading…</div>
const BoardTab = dynamic(() => import('./board-tab').then((m) => m.BoardTab), { loading: SectionLoading })
const CalendarTab = dynamic(() => import('./calendar-tab').then((m) => m.CalendarTab), { loading: SectionLoading })
const ActivityTab = dynamic(() => import('./activity-tab').then((m) => m.ActivityTab), { loading: SectionLoading })
const WatchlistTab = dynamic(() => import('./watchlist-tab').then((m) => m.WatchlistTab), { loading: SectionLoading })
const GovernanceTab = dynamic(() => import('./governance-tab').then((m) => m.GovernanceTab), { loading: SectionLoading })
const QuestionsTab = dynamic(() => import('./questions-tab').then((m) => m.QuestionsTab), { loading: SectionLoading })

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
function SectionRow({ current, period }: { current: CommandCenterSection; period: CommandCenterPeriod }) {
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
            href={sectionHrefKeepingPeriod(section, period)}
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

/** Refresh, which refetches every read on the page and then says when (PRD-292 §4.7, US-203). */
function RefreshControl() {
  const { refresh, refreshing, updated } = usePageRefresh()
  return (
    <>
      {updated && (
        <span className="self-center text-[11px] text-muted-foreground" role="status">
          {updated}
        </span>
      )}
      <button
        type="button"
        className="cc-btn"
        onClick={() => void refresh()}
        disabled={refreshing}
        aria-busy={refreshing}
        title="Refresh"
      >
        <RotateCw className={refreshing ? 'animate-spin' : undefined} style={{ width: 12, height: 12 }} />
        Refresh
      </button>
    </>
  )
}

/** The section's body. */
function SectionBody({ section, period }: { section: CommandCenterSection; period: CommandCenterPeriod }) {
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
  const activeSection = useCommandCenterSection()
  const rowShown = !useSubEntriesDrawn()

  // PRD-244 W1: one period drives the stats, the Summary tab's read and the
  // Activity stream. PRD-292 §4.9: it is the address's, so a reload and a move
  // between sections keep it.
  const { period, setPeriod } = useCommandCenterPeriod()

  // PRD-180 S1 (F090): real-time board push. Subscribes to the LISTEN/NOTIFY
  // SSE and invalidates the board cache on each pushed event (the board no
  // longer polls on an interval).
  useBoardEventStream(true)

  // F219: the clock is the reader's, so it is written after mount. Rendered on
  // the server it carried the server's time and zone, and React logged #418.
  const [dateline, setDateline] = useState('')
  useEffect(() => setDateline(todayDateline()), [])

  return (
    <div className="cc-page">
      <div className="cc-headrow">
        <div className="cc-head">
          <ViewerNotice />
          <p className="cc-eyebrow">{dateline ? `${COMMAND_CENTER_NAME} · ${dateline}` : COMMAND_CENTER_NAME}</p>
          <h1 className="cc-h1">{COMMAND_CENTER_SECTION_LABELS[activeSection]}</h1>
          <CommandCenterLede period={period} />
        </div>
        <div className="cc-actions">
          {periodShownOn(activeSection) && <PeriodSelect value={period} onChange={setPeriod} />}
          <RefreshControl />
        </div>
      </div>

      <CommandCenterNumbers period={period} />

      {/* PRD-222 US-020: the post-setup checklist, dual-surfaced here from the
          same server read-model the chat card reads (self-hides off the
          powerup/completed stages or once dismissed). */}
      <SetupChecklistCard className="my-3" />

      <div className={`cc-work${FILL_SECTIONS.has(activeSection) ? ' fill' : ''}`}>
        {rowShown && <SectionRow current={activeSection} period={period} />}

        <div className="cc-body">
          <SectionBody section={activeSection} period={period} />
        </div>
      </div>
    </div>
  )
}
