'use client'

/**
 * Agent Management in the Classic style: the head, the toolbar and the in-page tabs (Roster, Org Chart,
 * Skills), read from `?tab=` (PRD-244 W0).
 *
 * PRD-290 §4.8 — trimmed as Studio is: no number cards, no Configuration tab, no popups. A card opens the
 * agent's page and New agent opens the New agent form; the toolbar gains Needs attention.
 */
import { useEffect, useState } from 'react'
import { useSearchParams } from 'next/navigation'
import { motion } from 'framer-motion'
import { useInView } from 'react-intersection-observer'
import { Brain, Network, Users } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { PageHeader } from '@/components/shared/page-header'
import { SearchInput } from '@/components/shared/search-input'
import { FilterTabs, TabsContent } from '@/components/shared/filter-tabs'
import type { FilterTab } from '@/components/shared/filter-tabs'
import { ViewToggle } from '@/components/shared/view-toggle'
import { useViewMode } from '@/hooks/use-view-mode'
import { apiClient } from '@/lib/api-client'
import { agentTabOf } from '@/lib/agents/tabs'
import type { AgentTab } from '@/lib/agents/tabs'
import { AgentRoster } from './agent-roster'
import { WorkspaceSkillsTab } from './skills/workspace-skills-tab'
import { OrgChartTab } from './org-chart-tab'
import {
  AGENTS_ROUTE_HINT, CLASSIC_API_ERROR, CLASSIC_FAILED_BODY, CLASSIC_FAILED_TITLE, RETRY, ROSTER_LEDE, SEARCH_ROSTER,
} from './roster/roster-copy'
import { ClassicRosterFilters } from './roster/roster-filters'
import { ClassicRosterActions } from './roster/roster-head-actions'
import { useRosterData } from './roster/use-roster-data'
import { useRosterFilters } from './roster/use-roster-filters'

const FALLBACK_HTTP_STATUS = '500'

const TAB_DEFS: FilterTab[] = [
  { value: 'roster', label: 'Agent Roster', icon: Users },
  { value: 'org-chart', label: 'Org Chart', icon: Network },
  { value: 'skills', label: 'Skills', icon: Brain },
]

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

/** The tab `?tab=` asks for when the page opens or the link changes; an old `configuration` is the Roster. */
function useClassicTab(): [AgentTab, (tab: string) => void] {
  const [activeTab, setActiveTab] = useState<AgentTab>('roster')
  const requestedTab = useSearchParams()?.get('tab') ?? null
  useEffect(() => {
    if (requestedTab) setActiveTab(agentTabOf(requestedTab))
  }, [requestedTab])
  return [activeTab, (tab: string) => setActiveTab(agentTabOf(tab))]
}

export function AgentManagement() {
  const roster = useRosterData()
  const filters = useRosterFilters(roster.entries)
  const [activeTab, setActiveTab] = useClassicTab()
  const [viewMode, setViewMode] = useViewMode('agents')
  const [ref, inView] = useInView({ triggerOnce: true, threshold: 0.1 })
  useEffect(() => {
    apiClient.setCurrentPage('agents')
  }, [])
  const reveal = (delay: number) => ({
    initial: { opacity: 0, y: 20 },
    animate: inView ? { opacity: 1, y: 0 } : {},
    transition: { duration: 0.6, delay },
  })

  return (
    <div ref={ref} className="space-y-6">
      <PageHeader
        title="Agent"
        titleAccent="Management"
        eyebrow="Workforce · roster"
        lede={ROSTER_LEDE}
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
      />

      {!!roster.error && <AgentsFailed onRetry={roster.refresh} />}

      <motion.div {...reveal(0.2)} className="flex flex-col gap-4 sm:flex-row">
        <SearchInput value={filters.searchTerm} onChange={filters.setSearchTerm} placeholder={SEARCH_ROSTER} className="flex-1" />
        <ClassicRosterFilters counts={filters.counts} value={filters.filter} onChange={filters.setFilter} />
      </motion.div>

      <motion.div {...reveal(0.3)}>
        <FilterTabs tabs={TAB_DEFS} value={activeTab} onValueChange={setActiveTab} trailing={<ViewToggle value={viewMode} onChange={setViewMode} className="ml-auto" />}>
          <TabsContent value="roster" className="space-y-6">
            <AgentRoster
              entries={roster.entries}
              loading={roster.loading}
              searchTerm={filters.searchTerm}
              statusFilter={filters.filter}
              viewMode={viewMode}
            />
          </TabsContent>
          <TabsContent value="org-chart" className="space-y-6">
            <OrgChartTab />
          </TabsContent>
          <TabsContent value="skills" className="space-y-6">
            <WorkspaceSkillsTab viewMode={viewMode} />
          </TabsContent>
        </FilterTabs>
      </motion.div>
    </div>
  )
}
