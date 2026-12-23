'use client'

import { useState, useCallback } from 'react'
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
import { PageHeader } from '@/components/shared/page-header'
import { FilterTabs, TabsContent } from '@/components/shared/filter-tabs'
import { AnalyticsOverview } from './analytics-overview'
import { AnalyticsAgents } from './analytics-agents'
import { AnalyticsWorkflows } from './analytics-workflows'
import { AnalyticsDocuments } from './analytics-documents'
import { AnalyticsCosts } from './analytics-costs'
import { AnalyticsAdmin } from './analytics-admin'
import { AnalyticsComposio } from './analytics-composio'
import { AdminWorkspaceSwitcher } from './admin-workspace-switcher'

const TIME_RANGES = [
  { value: '7', label: '7 days' },
  { value: '30', label: '30 days' },
  { value: '90', label: '90 days' },
]

const DEFAULT_TAB = 'overview'
const OPEN_TABS = [DEFAULT_TAB, 'agents', 'workflows', 'documents', 'costs']
/** Platform-wide figures: these two tabs are a super admin's only. */
const SUPER_ADMIN_TABS = ['tools', 'admin']

/** The tab the address names, or Overview when it names none, or one this person cannot open (PRD-315 2.33). */
export function resolveAnalyticsTab(asked: string | null, isSuperAdmin: boolean): string {
  const tabs = isSuperAdmin ? [...OPEN_TABS, ...SUPER_ADMIN_TABS] : OPEN_TABS
  return asked && tabs.includes(asked) ? asked : DEFAULT_TAB
}

export function AnalyticsPage() {
  const searchParams = useSearchParams()
  const router = useRouter()
  const [timeRange, setTimeRange] = useState('30')
  const [wsLabel, setWsLabel] = useState<string | null>(null)
  // Platform-wide analytics (/api/admin/analytics/* and /api/analytics/composio/*) require literal super_admin.
  const { isSuperAdmin } = useSystemRole()
  const queryClient = useQueryClient()
  const days = parseInt(timeRange)
  const activeTab = resolveAnalyticsTab(searchParams?.get('tab') ?? null, isSuperAdmin)

  const handleRefresh = () => {
    queryClient.invalidateQueries({ queryKey: ['unified-analytics'] })
    queryClient.refetchQueries({ queryKey: ['unified-analytics'] })
  }

  const handleTabChange = useCallback((value: string) => {
    router.replace(`/analytics?tab=${value}`, { scroll: false })
  }, [router])

  const handleWorkspaceChange = useCallback((label: string) => {
    setWsLabel(label === 'My Workspace' ? null : label)
  }, [])

  const tabDefs = [
    { value: 'overview', label: 'Overview', icon: BarChart3 },
    { value: 'agents', label: 'Agents', icon: Bot },
    { value: 'workflows', label: 'Missions', icon: GitBranch },
    { value: 'documents', label: 'Documents', icon: FileText },
    { value: 'costs', label: 'LLM & Costs', icon: DollarSign },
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
        title="Workspace"
        titleAccent="Analytics"
        eyebrow={wsLabel ? `Books · ${wsLabel}` : "Books · decision economics"}
        lede="Cost per agent, cost per decision, and where the cache is paying for itself. Numbers the books read straight from execution."
        actions={
          <>
            {isSuperAdmin && <AdminWorkspaceSwitcher onWorkspaceChange={handleWorkspaceChange} />}

            <Select value={timeRange} onValueChange={setTimeRange}>
              <SelectTrigger aria-label="Time range" className="w-28 bg-secondary/50">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {TIME_RANGES.map(tr => (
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

        <TabsContent value="costs">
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
