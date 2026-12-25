'use client'

import { useState, useCallback } from 'react'
import dynamic from 'next/dynamic'
import { useRouter, useSearchParams } from 'next/navigation'
import {
  BarChart3,
  Bot,
  GitBranch,
  FileText,
  DollarSign,
  Wrench,
  Shield,
  RefreshCw,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useSystemRole } from '@/contexts/role-context'
import { useQueryClient } from '@tanstack/react-query'
import { analyticsRosterKey } from '@/hooks/unified-analytics/roster'
import { unifiedAnalyticsKeys } from '@/hooks/unified-analytics/shared'
import { PageHeader } from '@/components/shared/page-header'
import { FilterTabs, TabsContent } from '@/components/shared/filter-tabs'
import { AnalyticsOverview } from './analytics-overview'
import { AdminWorkspaceSwitcher } from './admin-workspace-switcher'
import {
  CostsTabLoading, DocumentsTabLoading, FiguresTabLoading, PlatformTabLoading, ToolsTabLoading,
} from './tab-loading'

// The page opens on Overview, which draws no chart: every other tab, and the chart library three of them need, loads
// when it is first opened.
const AnalyticsAgents = dynamic(() => import('./analytics-agents').then((m) => m.AnalyticsAgents), { loading: FiguresTabLoading })
const AnalyticsWorkflows = dynamic(() => import('./analytics-workflows').then((m) => m.AnalyticsWorkflows), { loading: FiguresTabLoading })
const AnalyticsDocuments = dynamic(() => import('./analytics-documents').then((m) => m.AnalyticsDocuments), { loading: DocumentsTabLoading })
const AnalyticsCosts = dynamic(() => import('./analytics-costs').then((m) => m.AnalyticsCosts), { loading: CostsTabLoading })
const AnalyticsComposio = dynamic(() => import('./analytics-composio').then((m) => m.AnalyticsComposio), { loading: ToolsTabLoading })
const AnalyticsAdmin = dynamic(() => import('./analytics-admin').then((m) => m.AnalyticsAdmin), { loading: PlatformTabLoading })

const TIME_RANGES = [
  { value: '7', label: '7 days' },
  { value: '30', label: '30 days' },
  { value: '90', label: '90 days' },
]
const DEFAULT_RANGE = '30'
const SHORTEST_RANGE = TIME_RANGES[0].value
/** The spend reads take a day too; the other tabs' reads refuse one (PRD-315 6.6). */
const COST_TIME_RANGES = [{ value: '1', label: '24 hours' }, ...TIME_RANGES]

const DEFAULT_TAB = 'overview'
const COSTS_TAB = 'costs'
const OPEN_TABS = [DEFAULT_TAB, 'agents', 'workflows', 'documents', COSTS_TAB]
/** Platform-wide figures: these two tabs are a super admin's only. */
const SUPER_ADMIN_TABS = ['tools', 'admin']

/** The tab the address names, or Overview when it names none, or one this person cannot open (PRD-315 2.33). */
export function resolveAnalyticsTab(asked: string | null, isSuperAdmin: boolean): string {
  const tabs = isSuperAdmin ? [...OPEN_TABS, ...SUPER_ADMIN_TABS] : OPEN_TABS
  return asked && tabs.includes(asked) ? asked : DEFAULT_TAB
}

/** The ranges this tab offers, and the one it is on: 24 hours, picked on LLM & Costs, is a week on another tab. */
export function rangeForTab(tab: string, picked: string): { readonly ranges: typeof TIME_RANGES; readonly value: string } {
  const ranges = tab === COSTS_TAB ? COST_TIME_RANGES : TIME_RANGES
  return { ranges, value: ranges.some(({ value }) => value === picked) ? picked : SHORTEST_RANGE }
}

export function AnalyticsPage() {
  const searchParams = useSearchParams()
  const router = useRouter()
  const [picked, setPicked] = useState(DEFAULT_RANGE)
  // The workspace a super admin looks at, null for their own. The id is kept with the name: two workspaces can share a
  // name, and every switch has to redraw the page for its figures to be read.
  const [lookedAt, setLookedAt] = useState<{ readonly id: string; readonly label: string } | null>(null)
  // Platform-wide analytics (/api/admin/analytics/* and /api/analytics/composio/*) require literal super_admin.
  const { isSuperAdmin } = useSystemRole()
  const queryClient = useQueryClient()
  const activeTab = resolveAnalyticsTab(searchParams?.get('tab') ?? null, isSuperAdmin)
  const { ranges, value: timeRange } = rangeForTab(activeTab, picked)
  const days = Number(timeRange)

  const handleRefresh = () => {
    // Documents read past the first batch are read only on a button, so a refetch skips them: they go back to unread.
    queryClient.resetQueries({ queryKey: unifiedAnalyticsKeys.moreDocuments() })
    // The agents the figures share are kept on their own: marked stale first, so the reads below ask for them again.
    queryClient.invalidateQueries({ queryKey: analyticsRosterKey() })
    // Reads what is on screen again now, and the other tabs' figures when they are next opened.
    queryClient.invalidateQueries({ queryKey: ['unified-analytics'] })
  }

  const handleTabChange = useCallback((value: string) => {
    router.replace(`/analytics?tab=${value}`, { scroll: false })
  }, [router])

  const handleWorkspaceChange = useCallback((id: string | null, label: string) => {
    setLookedAt(id === null ? null : { id, label })
  }, [])

  const tabDefs = [
    { value: 'overview', label: 'Overview', icon: BarChart3 },
    { value: 'agents', label: 'Agents', icon: Bot },
    { value: 'workflows', label: 'Missions', icon: GitBranch },
    { value: 'documents', label: 'Documents', icon: FileText },
    { value: COSTS_TAB, label: 'LLM & Costs', icon: DollarSign },
    ...(isSuperAdmin
      ? [
          { value: 'tools', label: 'Tools & Integrations', icon: Wrench },
          { value: 'admin', label: 'Admin', icon: Shield },
        ]
      : []),
  ]

  return (
    <div className="space-y-6">
      <div>
      <PageHeader
        title="Analytics"
        titleAccent=""
        eyebrow={lookedAt ? `Books · ${lookedAt.label}` : "Books · decision economics"}
        lede="Cost per agent, cost per decision, and where the cache is paying for itself. Numbers the books read straight from execution."
        actions={
          <>
            {isSuperAdmin && <AdminWorkspaceSwitcher onWorkspaceChange={handleWorkspaceChange} />}

            <Select value={timeRange} onValueChange={setPicked}>
              <SelectTrigger aria-label="Time range" className="w-28 bg-secondary/50">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {ranges.map(tr => (
                  <SelectItem key={tr.value} value={tr.value}>{tr.label}</SelectItem>
                ))}
              </SelectContent>
            </Select>

            <Button variant="outline" size="sm" onClick={handleRefresh}>
              <RefreshCw className="w-4 h-4 mr-2" />
              Refresh
            </Button>
          </>
        }
      />
      </div>

      <div>
      <FilterTabs tabs={tabDefs} value={activeTab} onValueChange={handleTabChange}>
        <TabsContent value="overview">
          <AnalyticsOverview days={days} />
        </TabsContent>

        <TabsContent value="agents">
          <AnalyticsAgents days={days} />
        </TabsContent>

        <TabsContent value="workflows">
          <AnalyticsWorkflows days={days} />
        </TabsContent>

        <TabsContent value="documents">
          <AnalyticsDocuments days={days} />
        </TabsContent>

        <TabsContent value={COSTS_TAB}>
          <AnalyticsCosts days={days} />
        </TabsContent>

        {isSuperAdmin && (
          <TabsContent value="tools">
            <AnalyticsComposio days={days} />
          </TabsContent>
        )}

        {isSuperAdmin && (
          <TabsContent value="admin">
            <AnalyticsAdmin days={days} />
          </TabsContent>
        )}
      </FilterTabs>
      </div>
    </div>
  )
}
