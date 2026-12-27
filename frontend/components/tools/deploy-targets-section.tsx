'use client'

/**
 * PRD-322 Wave 1 (US-104) — Additive unified capability filter and Deploy Targets panel on `/tools`.
 *
 * Rendered after the four PRD-315 folded developer blocks so existing page ordering and tests
 * stay completely untouched while surfacing cross-silo capability counts and deploy targets
 * from `GET /api/v1/connections`.
 */
import { useMemo, useState } from 'react'
import Link from 'next/link'
import { Rocket } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { useUnifiedConnections } from '@/hooks/use-unified-connections'
import type { UnifiedConnection } from '@/hooks/use-unified-connections'
import { settingsSectionHref } from '@/lib/settings/sections'
import { SectionHeading } from './app-grid'

type CapabilityFilter = 'all' | 'actions' | 'data_source' | 'deploy_target' | 'sandbox' | 'observability' | 'channel'

const FILTER_OPTIONS: readonly { readonly id: CapabilityFilter; readonly label: string }[] = [
  { id: 'all', label: 'All' },
  { id: 'actions', label: 'Actions' },
  { id: 'data_source', label: 'Data Sources' },
  { id: 'deploy_target', label: 'Deploy Targets' },
  { id: 'sandbox', label: 'Sandboxes' },
  { id: 'observability', label: 'Observability' },
  { id: 'channel', label: 'Channels' },
]

function matchesCapabilityFilter(item: UnifiedConnection, filter: CapabilityFilter): boolean {
  if (filter === 'all') return true
  if (filter === 'observability') return item.domain_category === 'observability'
  return item.capabilities.includes(filter)
}

function providerLabel(kind: string): string {
  if (kind === 'automatos_native') return 'Automatos Native'
  if (kind === 'composio') return 'Composio'
  if (kind === 'mcp') return 'MCP'
  if (kind === 'openapi') return 'OpenAPI'
  return kind
}

function ConnectionSummaryRow({ item }: { readonly item: UnifiedConnection }) {
  return (
    <li className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border/60 bg-card/60 px-3 py-2 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-medium text-foreground">{item.display_name}</span>
        <Badge variant="outline" className="text-xs font-normal">{providerLabel(item.provider_kind)}</Badge>
        {item.scope_tier && (
          <Badge variant="secondary" className="text-xs font-normal">{item.scope_tier}</Badge>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-1.5">
        {item.capabilities.map((cap) => (
          <Badge key={cap} variant="secondary" className="text-[11px] font-normal">{cap}</Badge>
        ))}
        <Badge variant={item.status === 'active' ? 'default' : 'outline'} className="text-[11px]">
          {item.status}
        </Badge>
      </div>
    </li>
  )
}

export function DeployTargetsSection({ canManage }: { readonly canManage: boolean }) {
  const { data } = useUnifiedConnections()
  const [filter, setFilter] = useState<CapabilityFilter>('all')

  const connections = useMemo(() => data?.connections ?? [], [data])
  const deployTargets = useMemo(
    () => connections.filter((c) => c.capabilities.includes('deploy_target')),
    [connections],
  )
  const filtered = useMemo(
    () => connections.filter((c) => matchesCapabilityFilter(c, filter)),
    [connections, filter],
  )

  if (!data?.available) return null

  return (
    <section
      aria-label="Connections by capability"
      className="space-y-4 pt-2"
      data-testid="unified-connections-overview"
    >
      <SectionHeading title="Connections by capability" count={connections.length} />

      <div className="flex flex-wrap gap-2" role="group" aria-label="Filter connections by capability">
        {FILTER_OPTIONS.map((option) => {
          const count = connections.filter((c) => matchesCapabilityFilter(c, option.id)).length
          const active = filter === option.id
          return (
            <Button
              key={option.id}
              type="button"
              size="sm"
              variant={active ? 'default' : 'outline'}
              aria-pressed={active}
              onClick={() => setFilter(option.id)}
              className="gap-1.5"
            >
              <span>{option.label}</span>
              <Badge variant="secondary" className="text-[11px]">{count}</Badge>
            </Button>
          )
        })}
      </div>

      {filter === 'all' ? (
        <div
          className="rounded-xl border border-border/60 bg-card/40 p-4 space-y-3"
          data-testid="deploy-targets-card"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Rocket className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
              <h3 className="text-sm font-semibold text-foreground">Deploy targets</h3>
              <Badge variant="secondary" className="text-xs">{deployTargets.length}</Badge>
            </div>
            {canManage && (
              <Link
                href={settingsSectionHref('credentials')}
                className="text-xs underline underline-offset-4 text-muted-foreground hover:text-foreground"
              >
                Manage credentials
              </Link>
            )}
          </div>
          {deployTargets.length === 0 ? (
            <p className="text-xs text-muted-foreground">
              No hosting or deploy targets connected yet. Connect a deploy target credential to publish preview and live releases from PDLC workflows.
            </p>
          ) : (
            <ul className="m-0 list-none space-y-2 p-0">
              {deployTargets.map((item) => <ConnectionSummaryRow key={item.id} item={item} />)}
            </ul>
          )}
        </div>
      ) : filtered.length === 0 ? (
        <p className="text-sm text-muted-foreground" data-testid="unified-connections-empty">
          No connections match this capability filter yet.
        </p>
      ) : (
        <ul className="m-0 list-none space-y-2 p-0" data-testid="unified-connections-list">
          {filtered.map((item) => <ConnectionSummaryRow key={item.id} item={item} />)}
        </ul>
      )}
    </section>
  )
}
