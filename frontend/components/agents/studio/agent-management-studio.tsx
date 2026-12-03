'use client'

/**
 * PRD-244 W5a (D8) — Agent Management in the Studio style: the editorial head, in-page tabs (the hub's
 * pattern), the Studio toolbar, composing the same tab bodies the Classic page mounts.
 *
 * PRD-290 §4.8 — trimmed as Classic is: no number cards, no Configuration tab, no popups. A card opens the
 * agent's page and New agent opens the New agent form; the toolbar gains Needs attention.
 */
import { useCallback } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'

import { SearchInput } from '@/components/shared/search-input'
import { useTabStripScroll } from '@/hooks/use-tab-strip-scroll'
import { useViewMode } from '@/hooks/use-view-mode'
import { ROSTER_HREF } from '@/lib/agents/agent-address'
import { AGENT_TAB_LABELS, AGENT_TAB_VALUES, agentTabOf } from '@/lib/agents/tabs'
import type { AgentTab } from '@/lib/agents/tabs'
import { AgentRoster } from '@/components/agents/agent-roster'
import { OrgChartTab } from '@/components/agents/org-chart-tab'
import { WorkspaceSkillsTab } from '@/components/agents/skills/workspace-skills-tab'
import {
  AGENTS_ROUTE_HINT, RETRY, ROSTER_EYEBROW, ROSTER_LEDE, ROSTER_TITLE, SEARCH_ROSTER, SECTIONS_LABEL, agentsCount,
  agentsFailed,
} from '@/components/agents/roster/roster-copy'
import { StudioRosterFilters, StudioViewToggle } from '@/components/agents/roster/roster-filters'
import { StudioRosterActions } from '@/components/agents/roster/roster-head-actions'
import { useRosterData } from '@/components/agents/roster/use-roster-data'
import { useRosterFilters } from '@/components/agents/roster/use-roster-filters'

const FALLBACK_HTTP_STATUS = 500

function httpStatusOf(error: unknown): number {
  return (error as { status?: number } | null)?.status ?? FALLBACK_HTTP_STATUS
}

function useTabFromAddress() {
  const router = useRouter()
  const searchParams = useSearchParams()
  const tab = agentTabOf(searchParams?.get('tab'))
  const selectTab = useCallback(
    (next: AgentTab) => {
      const params = new URLSearchParams(searchParams?.toString() ?? '')
      params.set('tab', next)
      router.replace(`${ROSTER_HREF}?${params.toString()}`)
    },
    [router, searchParams],
  )
  return { tab, selectTab }
}

export function AgentManagementStudio() {
  const roster = useRosterData()
  const filters = useRosterFilters(roster.entries)
  const [viewMode, setViewMode] = useViewMode('agents')
  const { tab, selectTab } = useTabFromAddress()
  // The same strip behaviour as the Command Centre and the hub — one hook.
  const tabStrip = useTabStripScroll(tab)
  const total = roster.entries.length

  return (
    <div className="cc-page">
      <div className="cc-headrow">
        <div className="cc-head">
          <p className="cc-eyebrow">
            {ROSTER_EYEBROW} · {AGENT_TAB_LABELS[tab]} · {agentsCount(total)}
          </p>
          <h1 className="cc-h1">{ROSTER_TITLE}</h1>
          <p className="cc-sub">{ROSTER_LEDE}</p>
        </div>
        <StudioRosterActions
          canEdit={roster.canEdit}
          refreshing={roster.fetching}
          refreshDisabled={roster.loading && !roster.error}
          onRefresh={roster.refresh}
        />
      </div>

      {!!roster.error && (
        <div className="cc-panel" role="alert" style={{ padding: 14 }}>
          <p className="cc-sub" style={{ margin: 0 }}>
            {agentsFailed(httpStatusOf(roster.error))} <code>{AGENTS_ROUTE_HINT}</code>.
          </p>
          <button type="button" className="cc-btn" style={{ marginTop: 10 }} onClick={roster.refresh}>
            {RETRY}
          </button>
        </div>
      )}

      <nav className="cc-tabs" aria-label={SECTIONS_LABEL} ref={tabStrip}>
        {AGENT_TAB_VALUES.map((key) => (
          <button
            key={key}
            type="button"
            className={`cc-tab${tab === key ? ' active' : ''}`}
            aria-current={tab === key ? 'page' : undefined}
            onClick={() => selectTab(key)}
          >
            <span>{AGENT_TAB_LABELS[key]}</span>
            {key === 'roster' && total > 0 && <span className="cc-tab-ct">{total}</span>}
          </button>
        ))}
      </nav>

      {tab === 'roster' && (
        <>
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
        </>
      )}

      {tab === 'org-chart' && <OrgChartTab />}
      {tab === 'skills' && <WorkspaceSkillsTab viewMode={viewMode} />}
    </div>
  )
}
