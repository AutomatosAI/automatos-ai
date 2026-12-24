'use client'

/**
 * PRD-286 Wave 2 — the head of Tools & Integrations, in both styles.
 *
 * The line above the title gives the catalogue's size ("N apps"). System admins also see when the
 * catalogue last synced and the Sync button (`POST /api/tools/sync`, useSyncToolsCache), which moved
 * here from the Marketplace's Applications tab. PRD-291: the head draws no number cards. PRD-315 4.4: the
 * page's one Add button is in the head, last (add-menu.tsx).
 */
import type { ReactNode } from 'react'
import { RefreshCw } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { PageHeader } from '@/components/shared/page-header'
import { useSystemRoleOptional } from '@/contexts/role-context'
import { useIntegrationsStatus, useSyncToolsCache, useToolsStats } from '@/hooks/use-tools-api'
import { formatRelative } from '@/lib/format-relative'
import { LAST_SYNCED, SYNC, SYNCING, appCount } from './copy'

export const TOOLS_TITLE = 'Tools &'
export const TOOLS_TITLE_ACCENT = 'Integrations'
export const TOOLS_EYEBROW = 'Workforce · what they can reach'
export const TOOLS_LEDE =
  'The third-party services your agents are authorised to call: GitHub, Slack, Stripe, Shopify, Notion, and the rest. Connect once, scope access, your agents do the work.'

/** PRD-318 US-301.4 (D2): describe what THIS install actually offers when the app catalogue is off. */
export function toolsLedeOf({
  appsShown,
  hasConnectors,
  hasServers,
  hasDatasources,
}: {
  readonly appsShown: boolean
  readonly hasConnectors: boolean
  readonly hasServers: boolean
  readonly hasDatasources: boolean
}): string {
  if (appsShown) return TOOLS_LEDE
  const parts: string[] = []
  if (hasConnectors) parts.push('custom API connectors')
  if (hasServers) parts.push('MCP servers')
  if (hasDatasources) parts.push('telemetry datasources')
  if (parts.length === 0) {
    return 'Search for databases, chat channels, AI models, or integrations available on this install.'
  }
  const joined = parts.length === 1 ? parts[0] : `${parts.slice(0, -1).join(', ')} and ${parts[parts.length - 1]}`
  return `What your agents can reach on this install: ${joined}. Search to find any integration or where it connects.`
}

/** "Last synced 3h ago" and Sync, for system admins only. */
export function ToolsSyncControls() {
  const isAdmin = useSystemRoleOptional()?.isAdmin === true
  const { data: integrationsStatus } = useIntegrationsStatus()
  const { data: stats } = useToolsStats()
  const sync = useSyncToolsCache()
  if (!isAdmin || integrationsStatus?.edition_disabled) return null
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

/** The catalogue's size, from `GET /api/tools/stats` (omitted when Composio is disabled by edition). */
function useCatalogueSize(): string | null {
  const editionDisabled = useIntegrationsStatus().data?.edition_disabled === true
  const { data: stats } = useToolsStats()
  return editionDisabled ? null : appCount(stats?.total_tools)
}

interface ToolsHeadProps {
  /** The Add button and its menu. */
  readonly add?: ReactNode
  readonly lede?: string
}

export function StudioToolsHead({ add, lede = TOOLS_LEDE }: ToolsHeadProps) {
  const size = useCatalogueSize()
  return (
    <div className="cc-headrow">
      <div className="cc-head">
        <p className="cc-eyebrow">{size ? `${TOOLS_EYEBROW} · ${size}` : TOOLS_EYEBROW}</p>
        <h1 className="cc-h1">Tools &amp; Integrations</h1>
        <p className="cc-sub">{lede}</p>
      </div>
      <div className="cc-actions">
        <ToolsSyncControls />
        {add}
      </div>
    </div>
  )
}

export function ClassicToolsHead({ add, lede = TOOLS_LEDE }: ToolsHeadProps) {
  const size = useCatalogueSize()
  return (
    <PageHeader
      title={TOOLS_TITLE}
      titleAccent={TOOLS_TITLE_ACCENT}
      eyebrow={size ? `${TOOLS_EYEBROW} · ${size}` : TOOLS_EYEBROW}
      lede={lede}
      actions={
        <div className="flex items-center gap-3 flex-wrap">
          {size && (
            <Badge variant="outline" className="text-primary border-primary/30">
              <div className="w-2 h-2 bg-[hsl(var(--success))] rounded-full animate-pulse mr-2" />
              {size}
            </Badge>
          )}
          <ToolsSyncControls />
          {add}
        </div>
      }
    />
  )
}
