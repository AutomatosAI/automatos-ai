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
import { Plus, Rocket } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { usePdlcDeployTargets } from '@/hooks/use-pdlc-deploy-targets'
import { useUnifiedConnections } from '@/hooks/use-unified-connections'
import type { UnifiedConnection } from '@/hooks/use-unified-connections'
import type { PdlcDeployTargetRecord } from '@/lib/api/pdlc-deploy-targets'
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

const CAPABILITY_LABELS: Readonly<Record<string, string>> = {
  actions: 'Actions',
  data_source: 'Data source',
  deploy_target: 'Deploy target',
  sandbox: 'Sandbox',
  triggers: 'Triggers',
  channel: 'Channel',
  notifications: 'Notifications',
}

const SCOPE_LABELS: Readonly<Record<string, string>> = {
  read_only: 'Read-only',
  standard: 'Standard',
  write_approved: 'Write approved',
}

function capabilitiesOf(item: UnifiedConnection): readonly string[] {
  return Array.isArray(item.capabilities) ? item.capabilities : []
}

function matchesCapabilityFilter(item: UnifiedConnection, filter: CapabilityFilter): boolean {
  if (filter === 'all') return true
  if (filter === 'observability') return item.domain_category === 'observability'
  return capabilitiesOf(item).includes(filter)
}

function providerLabel(kind: string): string {
  if (kind === 'automatos_native') return 'Automatos Native'
  if (kind === 'k8s_cluster_agent') return 'Kubernetes Cluster'
  if (kind === 'composio') return 'Composio'
  if (kind === 'mcp') return 'MCP'
  if (kind === 'openapi') return 'OpenAPI'
  return kind
}

function capabilityLabel(cap: string): string {
  return CAPABILITY_LABELS[cap] ?? cap.replace(/_/g, ' ')
}

function scopeLabel(scope: string): string {
  return SCOPE_LABELS[scope] ?? scope.replace(/_/g, ' ')
}

function statusDotClass(status: string): string {
  if (status === 'active' || status === 'online') return 'bg-emerald-500'
  if (status === 'pending' || status === 'pending_registration') return 'bg-amber-400'
  if (status === 'degraded' || status === 'expired' || status === 'revoked' || status === 'error') {
    return 'bg-destructive'
  }
  return 'bg-muted-foreground/60'
}

function toUnifiedTarget(target: PdlcDeployTargetRecord): UnifiedConnection {
  const isCluster = target.kind === 'cluster_agent'
  const rawCaps = Array.isArray(target.capabilities) ? target.capabilities : []
  const capabilities = rawCaps.includes('deploy_target') ? rawCaps : ['deploy_target', ...rawCaps]
  return {
    id: `pdlc-target:${target.id}`,
    name: target.provider,
    display_name: target.name,
    domain_category: 'cloud_and_sandboxes',
    capabilities,
    provider_kind: isCluster ? 'k8s_cluster_agent' : 'automatos_native',
    status: target.status,
    source_silo: 'pdlc_deploy_targets',
    scope_tier: null,
    alias: target.region_or_location ?? null,
    can_manage: true,
    metadata: target.metadata ? { ...target.metadata } : null,
  }
}

function mergePdlcDeployTargets(
  connections: readonly UnifiedConnection[],
  pdlcTargets: readonly PdlcDeployTargetRecord[],
): readonly UnifiedConnection[] {
  if (pdlcTargets.length === 0) return connections
  const existingIds = new Set(connections.map((c) => c.id))
  const existingKeys = new Set(
    connections
      .filter((c) => capabilitiesOf(c).includes('deploy_target'))
      .map((c) => `${c.name}::${c.display_name}`),
  )
  const extras = pdlcTargets
    .filter((t) => {
      if (existingIds.has(t.id) || existingIds.has(`credential:${t.id}`) || existingIds.has(`pdlc-target:${t.id}`)) {
        return false
      }
      if (t.kind !== 'cluster_agent' && existingKeys.has(`${t.provider}::${t.name}`)) return false
      return true
    })
    .map(toUnifiedTarget)
  return extras.length > 0 ? [...connections, ...extras] : connections
}

function ConnectionSummaryRow({ item }: { readonly item: UnifiedConnection }) {
  return (
    <li className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border/60 bg-card/60 px-3.5 py-2.5 text-sm">
      <div className="flex flex-wrap items-center gap-2 min-w-0">
        <span
          className={`h-2 w-2 shrink-0 rounded-full ${statusDotClass(item.status)}`}
          aria-hidden="true"
        />
        <span className="font-medium text-foreground truncate">{item.display_name}</span>
        <Badge variant="outline" className="text-xs font-normal">{providerLabel(item.provider_kind)}</Badge>
        {item.scope_tier && (
          <Badge variant="secondary" className="text-xs font-normal">{scopeLabel(item.scope_tier)}</Badge>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-1.5">
        {capabilitiesOf(item).map((cap) => (
          <Badge key={cap} variant="secondary" className="text-[11px] font-normal">
            {capabilityLabel(cap)}
          </Badge>
        ))}
        <Badge
          variant={item.status === 'active' || item.status === 'online' ? 'default' : 'outline'}
          className="text-[11px] capitalize"
        >
          {item.status.replace(/_/g, ' ')}
        </Badge>
      </div>
    </li>
  )
}

function DeployTargetsCard({
  deployTargets,
  canManage,
}: {
  readonly deployTargets: readonly UnifiedConnection[]
  readonly canManage: boolean
}) {
  const credentialsHref = settingsSectionHref('credentials')
  const firebaseConnectHref = `${credentialsHref}?open=new&type=google_firebase_hosting`
  const amplifyConnectHref = `${credentialsHref}?open=new&type=aws_amplify_hosting`
  return (
    <div
      className="rounded-xl border border-border/60 bg-card/40 p-3 space-y-2"
      data-testid="deploy-targets-card"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Rocket className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
          <h3 className="text-sm font-semibold text-foreground">Deploy targets</h3>
          <Badge variant="secondary" className="text-xs">{deployTargets.length}</Badge>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {canManage && deployTargets.length > 0 && (
            <>
              <Button asChild size="sm" variant="outline" className="h-7 gap-1 text-xs">
                <Link href={firebaseConnectHref}>
                  <Plus className="h-3 w-3" aria-hidden="true" />
                  Connect Firebase Hosting
                </Link>
              </Button>
              <Button asChild size="sm" variant="outline" className="h-7 gap-1 text-xs">
                <Link href={amplifyConnectHref}>
                  <Plus className="h-3 w-3" aria-hidden="true" />
                  Connect AWS Amplify
                </Link>
              </Button>
            </>
          )}
          <Link
            href="/pdlc/targets"
            className="text-xs underline underline-offset-4 text-muted-foreground hover:text-foreground"
          >
            Manage in PDLC Deploy Targets
          </Link>
          {canManage && (
            <Link
              href={credentialsHref}
              className="text-xs underline underline-offset-4 text-muted-foreground hover:text-foreground"
            >
              Manage credentials
            </Link>
          )}
        </div>
      </div>
      {deployTargets.length === 0 ? (
        <div className="flex flex-wrap items-center justify-between gap-2.5 rounded-lg border border-dashed border-border/70 bg-background/40 px-3 py-2.5">
          <p className="text-xs text-muted-foreground max-w-xl">
            No hosting targets connected yet. Connect Google Firebase Hosting ($0 Spark tier) or AWS Amplify to publish preview and live releases from site publish workflows.
          </p>
          {canManage && (
            <div className="flex flex-wrap items-center gap-2 min-w-0 max-w-full">
              <Button asChild size="sm" variant="secondary" className="gap-1.5">
                <Link href={firebaseConnectHref}>
                  <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                  Connect Firebase Hosting
                </Link>
              </Button>
              <Button asChild size="sm" variant="outline" className="gap-1.5">
                <Link href={amplifyConnectHref}>
                  <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                  Connect AWS Amplify
                </Link>
              </Button>
            </div>
          )}
        </div>
      ) : (
        <ul className="m-0 list-none space-y-2 p-0">
          {deployTargets.map((item) => <ConnectionSummaryRow key={item.id} item={item} />)}
        </ul>
      )}
    </div>
  )
}

export function DeployTargetsSection({ canManage }: { readonly canManage: boolean }) {
  const { data } = useUnifiedConnections()
  const { data: pdlcTargetsData } = usePdlcDeployTargets(Boolean(data?.available))
  const [filter, setFilter] = useState<CapabilityFilter>('all')

  const connections = useMemo(
    () => mergePdlcDeployTargets(data?.connections ?? [], pdlcTargetsData?.targets ?? []),
    [data, pdlcTargetsData],
  )
  const deployTargets = useMemo(
    () => connections.filter((c) => capabilitiesOf(c).includes('deploy_target')),
    [connections],
  )
  const otherConnections = useMemo(
    () => connections.filter((c) => !capabilitiesOf(c).includes('deploy_target')),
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
      className="space-y-3 pt-1"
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
        <div className="space-y-3">
          <DeployTargetsCard deployTargets={deployTargets} canManage={canManage} />
          {otherConnections.length > 0 && (
            <ul className="m-0 list-none space-y-2 p-0" data-testid="unified-connections-all-list">
              {otherConnections.map((item) => <ConnectionSummaryRow key={item.id} item={item} />)}
            </ul>
          )}
        </div>
      ) : filter === 'deploy_target' ? (
        <DeployTargetsCard deployTargets={deployTargets} canManage={canManage} />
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
