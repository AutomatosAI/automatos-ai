'use client'

/**
 * Remote & In-VPC MCP Servers (MCP-Out) section for `/tools` (PRD-295 Wave 2 · S2.2).
 *
 * Allows workspace admins to register Streamable HTTP MCP servers, refresh and inspect
 * icon-stripped tool schemas with strict risk labels, pin `allow_tools`, toggle
 * `trust_read_only_hints`, assign agents, and remove servers.
 */
import { useCallback, useEffect, useState } from 'react'
import { Server, Plus, RefreshCw, Trash2, ShieldAlert, ShieldCheck } from 'lucide-react'

import { apiClient } from '@/lib/api-client'

export interface McpToolPreview {
  name: string
  full_name: string
  description: string
  permission_level: 'read' | 'external_write' | 'destructive'
  requires_confirmation: boolean
  allowed: boolean
}

export interface McpServerView {
  name: string
  display_name: string
  endpoint_url: string
  credential_id: number | null
  allow_tools: string[]
  max_tools: number
  trust_read_only_hints: boolean
  agents: number[]
  discovered_tool_count: number
  effective_tool_count: number
  tools: McpToolPreview[]
}

export function McpConnectorsSection() {
  const [available, setAvailable] = useState<boolean | null>(null)
  const [servers, setServers] = useState<McpServerView[]>([])
  const [showForm, setShowForm] = useState(false)
  const [slug, setSlug] = useState('')
  const [displayName, setDisplayName] = useState('')
  const [endpointUrl, setEndpointUrl] = useState('')
  const [allowToolsInput, setAllowToolsInput] = useState('')
  const [agentsInput, setAgentsInput] = useState('')
  const [trustHints, setTrustHints] = useState(false)
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const refresh = useCallback(async () => {
    try {
      const res = await apiClient.get<{ servers: McpServerView[] }>('/api/mcp-connectors')
      setServers(res?.servers ?? [])
      setAvailable(true)
    } catch {
      setAvailable(false)
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])

  const handleSave = async () => {
    setStatusMsg(null)
    const name = slug.trim().toLowerCase()
    if (!name || !endpointUrl.trim().startsWith('https://')) {
      setStatusMsg('Provide a lowercase slug and an https:// endpoint URL.')
      return
    }
    const allow_tools = allowToolsInput
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)
    const agents = agentsInput
      .split(',')
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isInteger(n) && n > 0)

    setBusy(true)
    try {
      await apiClient.put(`/api/mcp-connectors/${encodeURIComponent(name)}`, {
        display_name: displayName.trim() || name,
        endpoint_url: endpointUrl.trim(),
        allow_tools,
        max_tools: 30,
        trust_read_only_hints: trustHints,
        agents,
      })
      setShowForm(false)
      setSlug('')
      setDisplayName('')
      setEndpointUrl('')
      setAllowToolsInput('')
      setAgentsInput('')
      setTrustHints(false)
      setStatusMsg(`Registered MCP server "${name}".`)
      await refresh()
    } catch (err: unknown) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed to save MCP server')
    } finally {
      setBusy(false)
    }
  }

  const handleRefreshTools = async (name: string) => {
    setBusy(true)
    setStatusMsg(null)
    try {
      const res = await apiClient.post<McpServerView>(`/api/mcp-connectors/${encodeURIComponent(name)}/refresh`, {})
      setStatusMsg(`Refreshed "${name}": ${res?.discovered_tool_count ?? 0} tool(s) discovered (icons stripped).`)
      await refresh()
    } catch (err: unknown) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed to refresh MCP server')
    } finally {
      setBusy(false)
    }
  }

  const handleRemove = async (name: string) => {
    setBusy(true)
    try {
      await apiClient.delete(`/api/mcp-connectors/${encodeURIComponent(name)}`)
      setStatusMsg(`Removed MCP server "${name}".`)
      await refresh()
    } finally {
      setBusy(false)
    }
  }

  if (available !== true) return null

  return (
    <section aria-label="MCP Servers" className="space-y-4 rounded-xl border border-border bg-card p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold">
            <Server className="h-4 w-4 text-primary" />
            Remote &amp; In-VPC MCP Servers
          </h2>
          <p className="text-xs text-muted-foreground">
            Streamable HTTP MCP-Out connectors with DNS pinning, icon stripping, allow-lists, and fail-closed risk classification.
          </p>
        </div>
        <button
          type="button"
          onClick={() => setShowForm((v) => !v)}
          className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:opacity-90"
        >
          <Plus className="h-3.5 w-3.5" />
          {showForm ? 'Close' : 'Add MCP Server'}
        </button>
      </div>

      {statusMsg && (
        <div role="status" className="rounded-md bg-muted px-3 py-2 text-xs text-foreground">
          {statusMsg}
        </div>
      )}

      {showForm && (
        <div className="space-y-3 rounded-lg border border-border bg-background p-4">
          <div className="grid gap-3 sm:grid-cols-2">
            <label className="space-y-1 text-xs">
              <span className="font-medium">Server Slug</span>
              <input
                type="text"
                value={slug}
                onChange={(e) => setSlug(e.target.value)}
                placeholder="e.g. githubmcp"
                className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
              />
            </label>
            <label className="space-y-1 text-xs">
              <span className="font-medium">Display Name</span>
              <input
                type="text"
                value={displayName}
                onChange={(e) => setDisplayName(e.target.value)}
                placeholder="GitHub MCP Server"
                className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
              />
            </label>
          </div>
          <label className="block space-y-1 text-xs">
            <span className="font-medium">HTTPS Endpoint URL</span>
            <input
              type="url"
              value={endpointUrl}
              onChange={(e) => setEndpointUrl(e.target.value)}
              placeholder="https://mcp.internal.corp/mcp"
              className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
            />
          </label>
          <div className="grid gap-3 sm:grid-cols-2">
            <label className="space-y-1 text-xs">
              <span className="font-medium">Pinned allow_tools (comma-separated)</span>
              <input
                type="text"
                value={allowToolsInput}
                onChange={(e) => setAllowToolsInput(e.target.value)}
                placeholder="list_issues, get_pull_request"
                className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
              />
            </label>
            <label className="space-y-1 text-xs">
              <span className="font-medium">Assigned Agent IDs</span>
              <input
                type="text"
                value={agentsInput}
                onChange={(e) => setAgentsInput(e.target.value)}
                placeholder="1, 2"
                className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
              />
            </label>
          </div>
          <label className="flex items-center gap-2 text-xs">
            <input
              type="checkbox"
              checked={trustHints}
              onChange={(e) => setTrustHints(e.target.checked)}
            />
            <span>Trust remote readOnlyHint annotations (admin-verified server only)</span>
          </label>
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleSave()}
            className="rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground disabled:opacity-50"
          >
            {busy ? 'Saving…' : 'Register MCP Server'}
          </button>
        </div>
      )}

      {servers.length === 0 ? (
        <p className="text-xs text-muted-foreground">No remote MCP servers registered yet.</p>
      ) : (
        <div className="space-y-3">
          {servers.map((srv) => (
            <div key={srv.name} className="space-y-2 rounded-lg border border-border p-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-medium">{srv.display_name}</span>
                    <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px]">{srv.name}</span>
                  </div>
                  <div className="text-xs text-muted-foreground">
                    {srv.endpoint_url} · {srv.effective_tool_count}/{srv.discovered_tool_count} tool(s) active · {srv.agents.length} agent(s)
                  </div>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleRefreshTools(srv.name)}
                    className="inline-flex items-center gap-1 rounded-md border border-border px-2.5 py-1 text-xs hover:bg-muted"
                  >
                    <RefreshCw className="h-3 w-3" />
                    Refresh Schemas
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleRemove(srv.name)}
                    aria-label={`Remove MCP ${srv.name}`}
                    className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs text-rose-600 hover:bg-rose-500/10"
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                </div>
              </div>
              {srv.tools.length > 0 && (
                <div className="flex flex-wrap gap-1.5 pt-1">
                  {srv.tools.slice(0, 12).map((t) => (
                    <span
                      key={t.name}
                      className="inline-flex items-center gap-1 rounded-full border border-border px-2 py-0.5 text-[11px]"
                    >
                      {t.requires_confirmation ? (
                        <ShieldAlert className="h-3 w-3 text-amber-500" />
                      ) : (
                        <ShieldCheck className="h-3 w-3 text-emerald-500" />
                      )}
                      {t.name} ({t.permission_level})
                    </span>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </section>
  )
}
