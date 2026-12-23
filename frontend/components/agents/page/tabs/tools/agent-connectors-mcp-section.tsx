'use client'

/**
 * PRD-318 US-302.5 (D12) — Read-only card on an agent's Tools tab naming every custom connector
 * and MCP server in the workspace and whether it reaches this agent.
 *
 * Fed by `GET /api/agents/{id}/integrations` (accessible to editors; never exposes endpoint URLs,
 * addresses, or credential IDs while `/api/partner-packs` and `/api/mcp-connectors` stay gated on
 * `workspace:manage`).
 */
import { useQuery } from '@tanstack/react-query'
import Link from 'next/link'

import { Button } from '@/components/ui/button'
import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { apiClient } from '@/lib/api-client'

export interface AgentConnectorSummary {
  readonly name: string
  readonly title: string
  readonly reaching: boolean
}

export interface AgentMcpSummary {
  readonly name: string
  readonly display_name: string
  readonly reaching: boolean
}

export interface AgentIntegrationsResponse {
  readonly connectors: readonly AgentConnectorSummary[]
  readonly mcp_servers: readonly AgentMcpSummary[]
}

function summaryLine(connectors: readonly AgentConnectorSummary[], mcpServers: readonly AgentMcpSummary[]): string {
  const parts: string[] = []
  if (connectors.length > 0) {
    const reaching = connectors.filter((c) => c.reaching).length
    parts.push(`${reaching} of ${connectors.length} connector${connectors.length === 1 ? '' : 's'}`)
  }
  if (mcpServers.length > 0) {
    const reaching = mcpServers.filter((s) => s.reaching).length
    parts.push(`${reaching} of ${mcpServers.length} MCP server${mcpServers.length === 1 ? '' : 's'}`)
  }
  return parts.join(' · ')
}

function IntegrationRow({ label, kind, reaching }: { readonly label: string; readonly kind: string; readonly reaching: boolean }) {
  return (
    <li className="flex items-center justify-between gap-2 rounded-md border border-border/50 px-3 py-2 text-xs">
      <div className="flex items-center gap-2 min-w-0">
        <span className="font-medium text-foreground truncate">{label}</span>
        <span className="rounded bg-muted px-1.5 py-0.5 text-[10px] text-muted-foreground">{kind}</span>
      </div>
      <span
        className={`shrink-0 rounded px-2 py-0.5 text-[11px] font-medium ${
          reaching ? 'bg-success/10 text-success' : 'bg-muted text-muted-foreground'
        }`}
      >
        {reaching ? 'Reaches this agent' : 'Does not reach this agent'}
      </span>
    </li>
  )
}

function errorStatus(err: unknown): number | undefined {
  return typeof (err as { status?: unknown } | null)?.status === 'number'
    ? (err as { status: number }).status
    : undefined
}

export function AgentConnectorsMcpSection({
  agentId,
  opening,
}: {
  readonly agentId: number
  readonly opening: CardOpening
}) {
  const { data, isError, error, refetch } = useQuery<AgentIntegrationsResponse>({
    queryKey: ['agent', agentId, 'integrations'],
    queryFn: () => apiClient.get<AgentIntegrationsResponse>(`/api/agents/${agentId}/integrations`),
    enabled: typeof agentId === 'number' && Number.isFinite(agentId),
    retry: false,
  })
  const status = errorStatus(error)
  if (isError && status !== 403 && status !== 404) {
    return (
      <SettingsCard
        title="Connectors & MCP servers"
        description="Read-only view of custom connectors and MCP servers for this agent."
        summary="Could not be loaded"
        testId="agent-connectors-mcp-error"
        {...opening}
      >
        <div className="flex items-center justify-between gap-3 py-3 text-xs">
          <span className="text-destructive">Connectors &amp; MCP servers could not be loaded.</span>
          <Button type="button" variant="outline" size="sm" onClick={() => void refetch()}>Try again</Button>
        </div>
      </SettingsCard>
    )
  }
  const connectors = data?.connectors ?? []
  const mcpServers = data?.mcp_servers ?? []
  if (connectors.length === 0 && mcpServers.length === 0) return null

  return (
    <SettingsCard
      title="Connectors & MCP servers"
      description={
        <span>
          Read-only view of custom connectors and MCP servers for this agent. Workspace admins manage access on{' '}
          <Link href="/tools" className="underline hover:text-foreground">Tools &amp; Integrations</Link>.
        </span>
      }
      summary={summaryLine(connectors, mcpServers)}
      testId="agent-connectors-mcp-card"
      {...opening}
    >
      <ul className="m-0 list-none space-y-2 py-3 p-0">
        {connectors.map((c) => (
          <IntegrationRow key={`connector-${c.name}`} label={c.title} kind="Connector" reaching={c.reaching} />
        ))}
        {mcpServers.map((s) => (
          <IntegrationRow key={`mcp-${s.name}`} label={s.display_name} kind="MCP server" reaching={s.reaching} />
        ))}
      </ul>
    </SettingsCard>
  )
}
