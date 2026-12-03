'use client'

/**
 * Agent Management in the Classic style: the head, the toolbar and the Roster.
 *
 * PRD-291 §4.8 — trimmed as Studio is: no number cards, no Configuration tab, no popups. A card opens the
 * agent's page and New agent opens the New agent form; the toolbar gains Needs attention.
 *
 * PRD-291 §4.10 (US-204, US-206) — the Roster, Org Chart and Skills are three pages at their own addresses, each
 * drawn under this one head and frame (`AgentsClassicFrame`). The row of links to them is drawn only where the
 * chrome on screen does not draw the menu's sub-entries (an installed theme built before SDK 1.8.0, O2).
 */
import { useEffect } from 'react'
import type { ReactNode } from 'react'
import Link from 'next/link'
import { motion } from 'framer-motion'
import { useInView } from 'react-intersection-observer'
import { Brain, Network, Users } from 'lucide-react'
import type { LucideIcon } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { PageHeader } from '@/components/shared/page-header'
import { SearchInput } from '@/components/shared/search-input'
import { ViewToggle } from '@/components/shared/view-toggle'
import { useSubEntriesDrawn } from '@/components/theme-host/use-sub-entries-drawn'
import { useAreaEntrance } from '@/hooks/use-area-entrance'
import { useViewMode } from '@/hooks/use-view-mode'
import { apiClient } from '@/lib/api-client'
import { AGENT_SECTIONS, AGENT_SECTION_HREFS, AGENT_SECTION_LABELS } from '@/lib/agents/tabs'
import type { AgentSection } from '@/lib/agents/tabs'
import { cn } from '@/lib/utils'
import { AgentRoster } from './agent-roster'
import {
  AGENTS_ROUTE_HINT, CLASSIC_API_ERROR, CLASSIC_FAILED_BODY, CLASSIC_FAILED_TITLE, RETRY, ROSTER_EYEBROW, ROSTER_LEDE,
  SEARCH_ROSTER, SECTIONS_LABEL,
} from './roster/roster-copy'
import { ClassicRosterFilters } from './roster/roster-filters'
import { ClassicRosterActions } from './roster/roster-head-actions'
import { useRosterData } from './roster/use-roster-data'
import { useRosterFilters } from './roster/use-roster-filters'

const FALLBACK_HTTP_STATUS = '500'

/**
 * The area the Roster, Org Chart and Skills share (hooks/use-area-entrance.ts): the Roster's entrance plays on
 * arriving in Agent Management, not on a move between its three pages.
 */
export const AGENTS_AREA = 'agent-management'

const SECTION_ICONS: Readonly<Record<AgentSection, LucideIcon>> = {
  roster: Users,
  'org-chart': Network,
  skills: Brain,
}

const LINK_ROW_CLASS =
  'inline-flex h-10 max-w-full items-center overflow-x-auto rounded-full border border-border/40 bg-secondary/40 p-1 text-muted-foreground scrollbar-hide'
const LINK_CLASS =
  'inline-flex min-h-[44px] items-center gap-1.5 whitespace-nowrap rounded-full px-3 py-1.5 text-sm font-medium transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring sm:min-h-0'
const CURRENT_LINK_CLASS = 'bg-background font-bold text-foreground'

function httpStatusOf(error: unknown): number | string {
  return (error as { status?: number } | null)?.status || FALLBACK_HTTP_STATUS
}

function AgentsFailed({ onRetry }: { readonly onRetry: () => void }) {
  return (
    <div className="rounded-2xl border border-[hsl(var(--destructive))]/20 bg-[hsl(var(--destructive))]/5 p-4">
      <div className="text-sm font-semibold text-[hsl(var(--destructive))]">{CLASSIC_FAILED_TITLE}</div>
      <div className="mt-1 text-sm text-muted-foreground">
        {CLASSIC_FAILED_BODY} <code className="rounded bg-secondary/40 px-1.5 py-0.5 text-xs">{AGENTS_ROUTE_HINT}</code>.
      </div>
      <div className="mt-3 flex gap-2">
        <Button variant="outline" size="sm" onClick={onRetry}>{RETRY}</Button>
      </div>
    </div>
  )
}

/** The row of links to the three pages, the current one marked; none where the menu draws them as sub-entries. */
function ClassicSectionLinks({ section }: { readonly section: AgentSection }) {
  if (useSubEntriesDrawn()) return null
  return (
    <nav aria-label={SECTIONS_LABEL} className={LINK_ROW_CLASS}>
      {AGENT_SECTIONS.map((key) => {
        const Icon = SECTION_ICONS[key]
        const label = AGENT_SECTION_LABELS[key]
        return (
          <Link
            key={key}
            href={AGENT_SECTION_HREFS[key]}
            aria-label={label}
            aria-current={section === key ? 'page' : undefined}
            className={cn(LINK_CLASS, section === key && CURRENT_LINK_CLASS)}
          >
            <Icon className="h-4 w-4" aria-hidden="true" />
            {/* the icon stands in for the label on a phone; the link keeps its name */}
            <span className="hidden sm:inline">{label}</span>
          </Link>
        )
      })}
    </nav>
  )
}

export interface AgentsClassicFrameProps {
  readonly section: AgentSection
  /** The head's controls (the Roster's Refresh and New agent). */
  readonly actions?: ReactNode
  /** A notice between the head and the row of links (the Roster's failed load). */
  readonly notice?: ReactNode
  readonly children: ReactNode
}

/** Agent Management's head and frame in the Classic style, shared by its three pages. */
export function AgentsClassicFrame({ section, actions, notice, children }: AgentsClassicFrameProps) {
  return (
    <div className="space-y-6">
      <PageHeader
        title="Agent"
        titleAccent="Management"
        eyebrow={`${ROSTER_EYEBROW} · ${AGENT_SECTION_LABELS[section].toLowerCase()}`}
        lede={ROSTER_LEDE}
        actions={actions}
      />
      {notice}
      <ClassicSectionLinks section={section} />
      {children}
    </div>
  )
}

/** The Roster (`/agents`) in the Classic style. */
export function AgentManagement() {
  const roster = useRosterData()
  const filters = useRosterFilters(roster.entries)
  const [viewMode, setViewMode] = useViewMode('agents')
  const [ref, inView] = useInView({ triggerOnce: true, threshold: 0.1 })
  const entrance = useAreaEntrance(AGENTS_AREA)
  useEffect(() => {
    apiClient.setCurrentPage('agents')
  }, [])
  const reveal = (delay: number) => ({
    initial: entrance ? { opacity: 0, y: 20 } : (false as const),
    animate: inView ? { opacity: 1, y: 0 } : {},
    transition: { duration: 0.6, delay },
  })

  return (
    <AgentsClassicFrame
      section="roster"
      actions={
        <>
          {!!roster.error && (
            <Badge variant="outline" className="border-[hsl(var(--destructive))]/30 bg-[hsl(var(--destructive))]/10 text-[hsl(var(--destructive))]">
              {CLASSIC_API_ERROR(httpStatusOf(roster.error))}
            </Badge>
          )}
          <ClassicRosterActions
            canEdit={roster.canEdit}
            refreshing={roster.fetching}
            refreshDisabled={roster.loading && !roster.error}
            onRefresh={roster.refresh}
          />
        </>
      }
      notice={!!roster.error && <AgentsFailed onRetry={roster.refresh} />}
    >
      <div ref={ref} className="space-y-6">
        <motion.div {...reveal(0.2)} className="flex flex-col gap-4 sm:flex-row">
          <SearchInput value={filters.searchTerm} onChange={filters.setSearchTerm} placeholder={SEARCH_ROSTER} className="flex-1" />
          <ClassicRosterFilters counts={filters.counts} value={filters.filter} onChange={filters.setFilter} />
          <ViewToggle value={viewMode} onChange={setViewMode} className="self-start sm:self-auto" />
        </motion.div>
        <motion.div {...reveal(0.3)}>
          <AgentRoster
            entries={roster.entries}
            loading={roster.loading}
            searchTerm={filters.searchTerm}
            statusFilter={filters.filter}
            viewMode={viewMode}
          />
        </motion.div>
      </div>
    </AgentsClassicFrame>
  )
}
