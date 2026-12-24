'use client'

/**
 * PRD-318 US-301 — Unified search results on `/tools`:
 *   301.1 Matches installed custom connectors, MCP servers, and telemetry datasources (plus supported
 *         Prometheus/Loki telemetry engines).
 *   301.2 Shows "Somewhere else" links for Knowledge Base, Channels, and Models (never sending an
 *         editor to a page they cannot open).
 *   301.3 Shows "Not listed? Add your own API" carrying the typed name over only when nothing matched,
 *         or explains honestly why connectors are off / unavailable / admin-only.
 */
import Link from 'next/link'
import { ArrowRight, ExternalLink, Plus } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { DEVELOPER_BLOCKS } from './developer-block-ids'
import { matchesTerm, type OtherPlaceMatch } from './other-places'
import type { DeveloperBlocksState } from './use-developer-blocks'
import type { ConnectPermission } from './use-tools-connect'

export interface OnPageMatch {
  readonly key: string
  readonly kind: 'Custom connector' | 'MCP server' | 'Telemetry datasource'
  readonly label: string
  readonly detail: string
  readonly blockId: string
  readonly open: () => void
}

/** Only the telemetry engines actually supported by `TelemetryDatasourceForm` (Prometheus & Loki). */
const TELEMETRY_ENGINE_KEYWORDS: ReadonlyArray<{ readonly engine: string; readonly label: string; readonly terms: readonly string[] }> = [
  { engine: 'prometheus', label: 'Prometheus', terms: ['prometheus', 'promql', 'metrics'] },
  { engine: 'loki', label: 'Loki', terms: ['loki', 'logql', 'logs'] },
]

function scrollToBlock(blockId: string, openCard: () => void) {
  openCard()
  if (typeof document !== 'undefined') {
    const el = document.getElementById(blockId)
    el?.scrollIntoView?.({ behavior: 'smooth', block: 'start' })
    el?.querySelector<HTMLElement>('button')?.focus({ preventScroll: true })
  }
}

function connectorMatches(needle: string, developer: DeveloperBlocksState): OnPageMatch[] {
  if (developer.connectors.available !== true || developer.connectors.loadError) return []
  return developer.connectors.packs
    .filter((pack) => `${pack.name} ${pack.title} ${pack.description ?? ''}`.toLowerCase().includes(needle))
    .map((pack) => ({
      key: `connector-${pack.name}`,
      kind: 'Custom connector' as const,
      label: pack.title || pack.name,
      detail: pack.description || `Installed connector (${pack.name})`,
      blockId: DEVELOPER_BLOCKS.connectors,
      open: () => scrollToBlock(DEVELOPER_BLOCKS.connectors, () => developer.openings.connectors.onOpenChange(true)),
    }))
}

function serverMatches(needle: string, developer: DeveloperBlocksState): OnPageMatch[] {
  if (developer.servers.available !== true || developer.servers.loadError) return []
  return developer.servers.servers
    .filter((server) => `${server.name} ${server.display_name ?? ''}`.toLowerCase().includes(needle))
    .map((server) => ({
      key: `mcp-${server.name}`,
      kind: 'MCP server' as const,
      label: server.display_name || server.name,
      detail: `Registered MCP server (${server.name})`,
      blockId: DEVELOPER_BLOCKS.servers,
      open: () => scrollToBlock(DEVELOPER_BLOCKS.servers, () => developer.openings.servers.onOpenChange(true)),
    }))
}

function datasourceMatches(needle: string, developer: DeveloperBlocksState): OnPageMatch[] {
  if (developer.datasources.available !== true || developer.datasources.loadError) return []
  const matchedEngines = new Set<string>()
  const out: OnPageMatch[] = []
  for (const ds of developer.datasources.datasources) {
    const hay = `${ds.name} ${ds.engine ?? ''}`.toLowerCase()
    if (!hay.includes(needle)) continue
    if (ds.engine) matchedEngines.add(ds.engine.toLowerCase())
    out.push({
      key: `ds-${ds.id}`,
      kind: 'Telemetry datasource',
      label: ds.name,
      detail: `Telemetry datasource (${ds.engine || 'telemetry'})`,
      blockId: DEVELOPER_BLOCKS.datasources,
      open: () => scrollToBlock(DEVELOPER_BLOCKS.datasources, () => developer.openings.datasources.onOpenChange(true)),
    })
  }
  for (const eng of TELEMETRY_ENGINE_KEYWORDS) {
    if (matchedEngines.has(eng.engine)) continue
    if (eng.terms.some((term) => matchesTerm(needle, term))) {
      out.push({
        key: `ds-engine-${eng.engine}`,
        kind: 'Telemetry datasource',
        label: `${eng.label} (Telemetry datasources)`,
        detail: 'Connect in Telemetry datasources on this page.',
        blockId: DEVELOPER_BLOCKS.datasources,
        open: () => scrollToBlock(DEVELOPER_BLOCKS.datasources, () => developer.openings.datasources.onOpenChange(true)),
      })
    }
  }
  return out
}

export function findOnPageMatches(query: string, developer: DeveloperBlocksState): OnPageMatch[] {
  const needle = query.trim().toLowerCase()
  if (needle.length < 2) return []
  return [
    ...connectorMatches(needle, developer),
    ...serverMatches(needle, developer),
    ...datasourceMatches(needle, developer),
  ]
}

export interface AddOwnApiPromptProps {
  readonly query: string
  readonly connectorsAvailable: boolean
  readonly connectorsLoading: boolean
  readonly connectorsLoadError: boolean
  readonly partnerToolsEnabled: boolean | undefined
  readonly permission: ConnectPermission
  readonly onAddOwnApi: (query: string) => void
}

export function AddOwnApiPrompt({
  query,
  connectorsAvailable,
  connectorsLoading,
  connectorsLoadError,
  partnerToolsEnabled,
  permission,
  onAddOwnApi,
}: AddOwnApiPromptProps) {
  const trimmed = query.trim()
  if (!trimmed || permission === 'unknown') return null
  if (permission === 'yes' && connectorsLoading) return null

  if (connectorsAvailable && !connectorsLoadError && permission === 'yes') {
    return (
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border/60 bg-muted/20 px-3 py-2 text-xs" data-testid="add-own-api-fallback">
        <span className="text-muted-foreground">
          Not listed? Add <strong className="text-foreground">{trimmed}</strong> as your own API connector.
        </span>
        <Button type="button" size="sm" variant="outline" className="h-7 gap-1.5 text-xs" onClick={() => onAddOwnApi(trimmed)}>
          <Plus className="h-3.5 w-3.5" aria-hidden="true" />
          Add your own API
        </Button>
      </div>
    )
  }
  if (connectorsLoadError) {
    return (
      <p className="rounded-md border border-border/50 bg-muted/20 px-3 py-2 text-xs text-muted-foreground" data-testid="add-own-api-disabled">
        Not listed? Custom connectors could not be loaded right now. Try again in the Custom connectors section below.
      </p>
    )
  }
  const reason = partnerToolsEnabled === false || (permission === 'yes' && !connectorsAvailable)
    ? 'Custom connectors are off on this install.'
    : 'Custom API connectors can be added by a workspace owner or admin.'
  return (
    <p className="rounded-md border border-border/50 bg-muted/20 px-3 py-2 text-xs text-muted-foreground" data-testid="add-own-api-disabled">
      Not listed? {reason}
    </p>
  )
}

export interface ToolsSearchResultsProps {
  readonly query: string
  readonly onPage: readonly OnPageMatch[]
  readonly somewhereElse: readonly OtherPlaceMatch[]
  readonly fallback?: React.ReactNode
}

export function ToolsSearchResults({ query, onPage, somewhereElse, fallback }: ToolsSearchResultsProps) {
  if (!query.trim()) return null
  if (onPage.length === 0 && somewhereElse.length === 0 && !fallback) return null

  return (
    <section aria-label="Search matches" className="space-y-3" data-testid="tools-search-results">
      {onPage.length > 0 && (
        <div className="space-y-1.5" data-testid="search-on-this-page">
          <h2 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">On this page</h2>
          <ul className="m-0 list-none space-y-1.5 p-0">
            {onPage.map((hit) => (
              <li key={hit.key}>
                <button
                  type="button"
                  onClick={hit.open}
                  className="flex w-full items-center justify-between gap-3 rounded-md border border-border/60 bg-background/60 px-3 py-2 text-left text-xs hover:border-primary/40 hover:bg-muted/40"
                >
                  <span className="min-w-0">
                    <span className="font-medium text-foreground">{hit.label}</span>
                    <span className="ml-2 rounded bg-muted px-1.5 py-0.5 text-[10px] text-muted-foreground">{hit.kind}</span>
                    <span className="mt-0.5 block truncate text-muted-foreground">{hit.detail}</span>
                  </span>
                  <ArrowRight className="h-3.5 w-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}

      {somewhereElse.length > 0 && (
        <div className="space-y-1.5" data-testid="search-somewhere-else">
          <h2 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Somewhere else</h2>
          <ul className="m-0 list-none space-y-1.5 p-0">
            {somewhereElse.map((place) => (
              <li key={place.id} data-testid={`somewhere-else-${place.id}`}>
                {place.href ? (
                  <Link
                    href={place.href}
                    className="flex items-center justify-between gap-3 rounded-md border border-border/60 bg-background/60 px-3 py-2 text-xs hover:border-primary/40 hover:bg-muted/40"
                  >
                    <span className="min-w-0">
                      <span className="font-medium text-foreground">{place.label}</span>
                      <span className="mt-0.5 block text-muted-foreground">{place.description}</span>
                      {place.accessNote && <span className="mt-0.5 block text-[11px] text-muted-foreground">{place.accessNote}</span>}
                    </span>
                    <ExternalLink className="h-3.5 w-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
                  </Link>
                ) : (
                  <div className="rounded-md border border-border/50 bg-muted/20 px-3 py-2 text-xs">
                    <span className="font-medium text-foreground">{place.label}</span>
                    <span className="mt-0.5 block text-muted-foreground">{place.description}</span>
                    {place.accessNote && <span className="mt-0.5 block text-[11px] text-muted-foreground">{place.accessNote}</span>}
                  </div>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}

      {fallback}
    </section>
  )
}
