'use client'

/**
 * PRD-244 W5a (D8) — Agent Management in the Studio style: the editorial head, the Studio toolbar and the Roster.
 *
 * PRD-291 §4.8 — trimmed as Classic is: no number cards, no Configuration tab, no popups. A card opens the
 * agent's page and New agent opens the New agent form; the toolbar gains Needs attention.
 *
 * PRD-291 §4.10 (US-204, US-206) — the Roster, Org Chart and Skills are three pages at their own addresses, each
 * drawn under this one head and frame (`AgentsStudioFrame`). The menu's sub-entries lead to them; the frame's own
 * row of links (Roster, Org Chart, Skills) is drawn only where the chrome on screen does not draw sub-entries (an
 * installed theme built before SDK 1.8.0, O2), so every page stays reachable.
 */
import type { ReactNode } from 'react'
import Link from 'next/link'

import { SearchInput } from '@/components/shared/search-input'
import { useSubEntriesDrawn } from '@/components/theme-host/use-sub-entries-drawn'
import { useTabStripScroll } from '@/hooks/use-tab-strip-scroll'
import { useViewMode } from '@/hooks/use-view-mode'
import { AGENT_SECTIONS, AGENT_SECTION_HREFS, AGENT_SECTION_LABELS } from '@/lib/agents/tabs'
import type { AgentSection } from '@/lib/agents/tabs'
import { AgentRoster } from '@/components/agents/agent-roster'
import {
  AGENTS_ROUTE_HINT, RETRY, ROSTER_EYEBROW, ROSTER_LEDE, ROSTER_TITLE, SEARCH_ROSTER, SECTIONS_LABEL, agentsCount,
  agentsFailed,
} from '@/components/agents/roster/roster-copy'
import { StudioRosterFilters, StudioViewToggle } from '@/components/agents/roster/roster-filters'
import { StudioRosterActions } from '@/components/agents/roster/roster-head-actions'
import { useRosterData } from '@/components/agents/roster/use-roster-data'
import { useRosterFilters } from '@/components/agents/roster/use-roster-filters'

const FALLBACK_HTTP_STATUS = 500
const EYEBROW_SEPARATOR = ' · '

function httpStatusOf(error: unknown): number {
  return (error as { status?: number } | null)?.status ?? FALLBACK_HTTP_STATUS
}

/** "Workforce · Roster · 6 agents" on the Roster; "Workforce · Org Chart" on a page that does not read the agents. */
function eyebrowOf(section: AgentSection, count: number | undefined): string {
  const words = [ROSTER_EYEBROW, AGENT_SECTION_LABELS[section]]
  return (count === undefined ? words : [...words, agentsCount(count)]).join(EYEBROW_SEPARATOR)
}

interface SectionLinksProps {
  readonly section: AgentSection
  readonly count?: number
}

/** The row of links to the three pages, the current one marked; none where the menu draws them as sub-entries. */
function StudioSectionLinks({ section, count }: SectionLinksProps) {
  const subEntriesDrawn = useSubEntriesDrawn()
  // The same strip behaviour as the Command Centre and the hub — one hook.
  const tabStrip = useTabStripScroll(section)
  if (subEntriesDrawn) return null

  return (
    <nav className="cc-tabs" aria-label={SECTIONS_LABEL} ref={tabStrip}>
      {AGENT_SECTIONS.map((key) => (
        <Link
          key={key}
          href={AGENT_SECTION_HREFS[key]}
          className={`cc-tab${section === key ? ' active' : ''}`}
          aria-current={section === key ? 'page' : undefined}
        >
          <span>{AGENT_SECTION_LABELS[key]}</span>
          {key === 'roster' && count !== undefined && count > 0 && <span className="cc-tab-ct">{count}</span>}
        </Link>
      ))}
    </nav>
  )
}

export interface AgentsStudioFrameProps {
  readonly section: AgentSection
  /** The Roster's agent count, on the eyebrow and the Roster link; the other pages do not read the agents. */
  readonly count?: number
  /** The head's controls (the Roster's Refresh and New agent). */
  readonly actions?: ReactNode
  /** A notice between the head and the row of links (the Roster's failed load). */
  readonly notice?: ReactNode
  readonly children: ReactNode
}

/** Agent Management's head and frame in the Studio style, shared by its three pages. */
export function AgentsStudioFrame({ section, count, actions, notice, children }: AgentsStudioFrameProps) {
  return (
    <div className="cc-page">
      <div className="cc-headrow">
        <div className="cc-head">
          <p className="cc-eyebrow">{eyebrowOf(section, count)}</p>
          <h1 className="cc-h1">{ROSTER_TITLE}</h1>
          <p className="cc-sub">{ROSTER_LEDE}</p>
        </div>
        {actions}
      </div>
      {notice}
      <StudioSectionLinks section={section} count={count} />
      {children}
    </div>
  )
}

function RosterFailed({ error, onRetry }: { readonly error: unknown; readonly onRetry: () => void }) {
  return (
    <div className="cc-panel" role="alert" style={{ padding: 14 }}>
      <p className="cc-sub" style={{ margin: 0 }}>
        {agentsFailed(httpStatusOf(error))} <code>{AGENTS_ROUTE_HINT}</code>.
      </p>
      <button type="button" className="cc-btn" style={{ marginTop: 10 }} onClick={onRetry}>
        {RETRY}
      </button>
    </div>
  )
}

/** The Roster (`/agents`) in the Studio style. */
export function AgentManagementStudio() {
  const roster = useRosterData()
  const filters = useRosterFilters(roster.entries)
  const [viewMode, setViewMode] = useViewMode('agents')

  return (
    <AgentsStudioFrame
      section="roster"
      count={roster.entries.length}
      actions={
        <StudioRosterActions
          canEdit={roster.canEdit}
          refreshing={roster.fetching}
          refreshDisabled={roster.loading && !roster.error}
          onRefresh={roster.refresh}
        />
      }
      notice={!!roster.error && <RosterFailed error={roster.error} onRetry={roster.refresh} />}
    >
      <div className="cc-toolbar">
        <SearchInput
          value={filters.searchTerm}
          onChange={filters.setSearchTerm}
          placeholder={SEARCH_ROSTER}
          className="flex-1 cc-search"
        />
        <StudioRosterFilters counts={filters.counts} value={filters.filter} onChange={filters.setFilter} />
        <StudioViewToggle value={viewMode} onChange={setViewMode} />
      </div>
      <AgentRoster
        entries={roster.entries}
        loading={roster.loading}
        searchTerm={filters.searchTerm}
        statusFilter={filters.filter}
        viewMode={viewMode}
      />
    </AgentsStudioFrame>
  )
}
