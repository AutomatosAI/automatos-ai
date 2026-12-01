'use client'

/**
 * PRD-286 Wave 2 — the head of Tools & Integrations and its stats row, in both styles.
 *
 * The line above the title gives the catalogue's size ("N apps"). System admins also see when the
 * catalogue last synced and the Sync button (`POST /api/tools/sync`, useSyncToolsCache), which moved
 * here from the Marketplace's Applications tab. The stats are Connected apps, Needs connecting,
 * Tools available and Triggers.
 */
import { AlertCircle, CheckCircle, RefreshCw, Wrench, Zap } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { PageHeader } from '@/components/shared/page-header'
import { StatsBar, type StatItem } from '@/components/shared/stats-bar'
import { useSystemRoleOptional } from '@/contexts/role-context'
import { useSyncToolsCache, useToolsStats } from '@/hooks/use-tools-api'
import { formatRelative } from '@/lib/format-relative'
import type { ToolsStatsValues } from './app-view'
import { LAST_SYNCED, SYNC, SYNCING, appCount } from './copy'

export const TOOLS_TITLE = 'Tools &'
export const TOOLS_TITLE_ACCENT = 'Integrations'
export const TOOLS_EYEBROW = 'Workforce · what they can reach'
export const TOOLS_LEDE =
  'The third-party services your agents are authorised to call: GitHub, Slack, Stripe, Shopify, Notion, and the rest. Connect once, scope access, your agents do the work.'

/** "Last synced 3h ago" and Sync, for system admins only. */
export function ToolsSyncControls() {
  const isAdmin = useSystemRoleOptional()?.isAdmin === true
  const { data: stats } = useToolsStats()
  const sync = useSyncToolsCache()
  if (!isAdmin) return null
  return (
    <div className="flex items-center gap-3" data-testid="tools-sync">
      <span className="text-xs text-muted-foreground">
        {LAST_SYNCED} {formatRelative(stats?.last_synced ?? null)}
      </span>
      <Button
        variant="outline"
        size="sm"
        onClick={() => sync.mutate('full')}
        disabled={sync.isLoading}
        className="gap-2 text-muted-foreground hover:text-foreground"
      >
        <RefreshCw className={`w-3.5 h-3.5 ${sync.isLoading ? 'animate-spin' : ''}`} />
        {sync.isLoading ? SYNCING : SYNC}
      </Button>
    </div>
  )
}

/** The catalogue's size, from `GET /api/tools/stats`. */
function useCatalogueSize(): string {
  const { data: stats } = useToolsStats()
  return appCount(stats?.total_tools)
}

export function StudioToolsHead() {
  const size = useCatalogueSize()
  return (
    <div className="cc-headrow">
      <div className="cc-head">
        <p className="cc-eyebrow">{TOOLS_EYEBROW} · {size}</p>
        <h1 className="cc-h1">Tools &amp; Integrations</h1>
        <p className="cc-sub">{TOOLS_LEDE}</p>
      </div>
      <div className="cc-actions">
        <ToolsSyncControls />
      </div>
    </div>
  )
}

export function ClassicToolsHead() {
  const size = useCatalogueSize()
  return (
    <PageHeader
      title={TOOLS_TITLE}
      titleAccent={TOOLS_TITLE_ACCENT}
      eyebrow={`${TOOLS_EYEBROW} · ${size}`}
      lede={TOOLS_LEDE}
      actions={
        <div className="flex items-center gap-3 flex-wrap">
          <Badge variant="outline" className="text-primary border-primary/30">
            <div className="w-2 h-2 bg-[hsl(var(--success))] rounded-full animate-pulse mr-2" />
            {size}
          </Badge>
          <ToolsSyncControls />
        </div>
      }
    />
  )
}

interface ToolsStatsProps {
  readonly stats: ToolsStatsValues
  readonly loading: boolean
}

export function StudioToolsStats({ stats, loading }: ToolsStatsProps) {
  const cells = [
    { label: 'CONNECTED APPS', value: stats.connectedApps, tone: stats.connectedApps > 0 ? 'ok' : '', delta: 'active' },
    { label: 'NEEDS CONNECTING', value: stats.needsConnecting, tone: stats.needsConnecting > 0 ? 'warn' : '', delta: 'agents need them' },
    { label: 'TOOLS AVAILABLE', value: stats.toolsAvailable, tone: '', delta: 'actions' },
    { label: 'TRIGGERS', value: stats.triggers, tone: '', delta: 'available' },
  ]
  return (
    <div className="cc-stats" aria-label="Integration statistics">
      {cells.map((c) => (
        <div key={c.label} className="cell">
          <div className="l">{c.label}</div>
          <div className={`v ${c.tone}`}>{loading ? '—' : String(c.value)}</div>
          <span className="delta">{c.delta}</span>
        </div>
      ))}
    </div>
  )
}

export function ClassicToolsStats({ stats, loading }: ToolsStatsProps) {
  const items: StatItem[] = [
    { label: 'Connected Apps', value: String(stats.connectedApps), change: 'Active', icon: CheckCircle, iconColor: 'text-[hsl(var(--success))]', globalIconKey: 'global_channel' },
    { label: 'Needs Connecting', value: String(stats.needsConnecting), change: 'Agents need them', icon: AlertCircle, iconColor: 'text-[hsl(var(--warning))]' },
    { label: 'Tools Available', value: String(stats.toolsAvailable), change: 'Actions', icon: Wrench, iconColor: 'text-[hsl(var(--agent))]', globalIconKey: 'global_tool' },
    { label: 'Triggers', value: String(stats.triggers), change: 'Available', icon: Zap, iconColor: 'text-primary', globalIconKey: 'global_trigger' },
  ]
  return <StatsBar stats={items} loading={loading} />
}
