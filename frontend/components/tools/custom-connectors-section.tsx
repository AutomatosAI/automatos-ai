'use client'

/**
 * Custom Connectors & Plane 1 Connections section for `/tools` (PRD-295 Wave 1 · S1.3).
 *
 * Shows workspace custom HTTP packs (v1/v2), Plane 1 in-core credentials (`github_app`,
 * `oauth2_app_connection`, `generic_api`) with 4-state health badges, a 2-click GitHub App
 * Manifest helper button, starter pack loader, and live read-only dry-run tester.
 * Stays quietly hidden when `PARTNER_TOOLS_ENABLED` is off (404) or caller lacks manage rights.
 */
import { useCallback, useEffect, useState } from 'react'
import { CheckCircle2, AlertTriangle, Plug, Play, Plus, Trash2, ExternalLink } from 'lucide-react'

import { apiClient } from '@/lib/api-client'

export interface PackOperationDetail {
  tool?: string
  name: string
  method: string
  path: string
  risk: 'read' | 'external_write' | 'destructive'
  requires_confirmation: boolean
}

export interface PackToolInfo {
  name: string
  description: string
  scope?: string
  operations: string[]
}

export interface InstalledPackView {
  name: string
  title: string
  version: string
  schema?: string
  auth_driver?: string
  description: string
  credential_id: number | null
  agents: number[]
  tools: PackToolInfo[]
  operation_details?: PackOperationDetail[]
}

export interface ConnectorConnectionView {
  id: number
  name: string
  driver: string
  driver_label: string
  health: 'connected' | 'expired' | 'needs_test' | 'disabled'
  test_status?: string | null
  test_message?: string | null
}

export interface StarterPackView {
  id: string
  name: string
  title: string
  version: string
  schema: string
  auth_driver: string
  description: string
  pack: Record<string, unknown>
}

const HEALTH_BADGE: Record<ConnectorConnectionView['health'], { label: string; cls: string }> = {
  connected: { label: 'Connected', cls: 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300' },
  expired: { label: 'Expired', cls: 'bg-rose-500/15 text-rose-700 dark:text-rose-300' },
  needs_test: { label: 'Not tested', cls: 'bg-amber-500/15 text-amber-700 dark:text-amber-300' },
  disabled: { label: 'Disabled', cls: 'bg-muted text-muted-foreground' },
}

export function buildGitHubAppManifest(origin: string): string {
  return JSON.stringify({
    name: 'Automatos PDLC Connector',
    url: origin || 'http://localhost:3000',
    public: false,
    default_permissions: {
      contents: 'write',
      issues: 'write',
      pull_requests: 'write',
      checks: 'read',
      metadata: 'read',
    },
    default_events: ['issues', 'pull_request', 'check_suite'],
  })
}

export function CustomConnectorsSection() {
  const [available, setAvailable] = useState<boolean | null>(null)
  const [packs, setPacks] = useState<InstalledPackView[]>([])
  const [connections, setConnections] = useState<ConnectorConnectionView[]>([])
  const [starters, setStarters] = useState<StarterPackView[]>([])
  const [showEditor, setShowEditor] = useState(false)
  const [packJson, setPackJson] = useState('')
  const [selectedCredId, setSelectedCredId] = useState<string>('')
  const [agentIdsInput, setAgentIdsInput] = useState('')
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [dryRunOutput, setDryRunOutput] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const refresh = useCallback(async () => {
    try {
      const [packsRes, connRes, catRes] = await Promise.all([
        apiClient.get<{ packs: InstalledPackView[] }>('/api/partner-packs'),
        apiClient.get<{ connections: ConnectorConnectionView[] }>('/api/partner-packs/connections'),
        apiClient.get<{ starters: StarterPackView[] }>('/api/partner-packs/catalog'),
      ])
      setPacks(packsRes?.packs ?? [])
      setConnections(connRes?.connections ?? [])
      setStarters(catRes?.starters ?? [])
      setAvailable(true)
    } catch {
      setAvailable(false)
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])

  const handleLoadStarter = (starter: StarterPackView) => {
    setPackJson(JSON.stringify(starter.pack, null, 2))
    setShowEditor(true)
    setStatusMsg(`Loaded starter pack "${starter.title}" (${starter.schema}).`)
  }

  const handleInstall = async () => {
    setStatusMsg(null)
    let parsed: Record<string, unknown>
    try {
      parsed = JSON.parse(packJson) as Record<string, unknown>
    } catch {
      setStatusMsg('Pack JSON is not valid JSON.')
      return
    }
    const name = String(parsed.name || '').trim()
    const credId = Number(selectedCredId)
    if (!name || !Number.isFinite(credId) || credId <= 0) {
      setStatusMsg('Provide valid pack JSON with a "name" and select a workspace connection.')
      return
    }
    const agents = agentIdsInput
      .split(',')
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isInteger(n) && n > 0)

    setBusy(true)
    try {
      await apiClient.put(`/api/partner-packs/${encodeURIComponent(name)}`, {
        pack: parsed,
        credential_id: credId,
        agents,
      })
      setShowEditor(false)
      setStatusMsg(`Installed custom connector "${name}".`)
      await refresh()
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Failed to install pack'
      setStatusMsg(msg)
    } finally {
      setBusy(false)
    }
  }

  const handleRemove = async (name: string) => {
    setBusy(true)
    try {
      await apiClient.delete(`/api/partner-packs/${encodeURIComponent(name)}`)
      setStatusMsg(`Removed custom connector "${name}".`)
      await refresh()
    } finally {
      setBusy(false)
    }
  }

  const handleDryRun = async (pack: InstalledPackView) => {
    const readOp = (pack.operation_details ?? []).find(
      (op) => op.method === 'GET' && op.risk === 'read' && Boolean(op.tool)
    )
    if (!readOp || !readOp.tool) {
      setDryRunOutput('No read-only GET operation available for dry-run in this pack.')
      return
    }
    setBusy(true)
    setDryRunOutput(null)
    try {
      const res = await apiClient.post<{ fenced_preview?: string; result?: unknown }>(
        `/api/partner-packs/${encodeURIComponent(pack.name)}/dry-run`,
        { tool: readOp.tool, operation: readOp.name, arguments: {} }
      )
      setDryRunOutput(res?.fenced_preview || JSON.stringify(res?.result ?? {}, null, 2))
    } catch (err: unknown) {
      setDryRunOutput(err instanceof Error ? err.message : 'Dry-run failed')
    } finally {
      setBusy(false)
    }
  }

  if (available !== true) return null

  const origin = typeof window !== 'undefined' ? window.location.origin : 'http://localhost:3000'

  return (
    <section aria-label="Custom Connectors" className="space-y-4 rounded-xl border border-border bg-card p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold">
            <Plug className="h-4 w-4 text-primary" />
            Custom Connectors &amp; Direct Auth
          </h2>
          <p className="text-xs text-muted-foreground">
            Declarative HTTP packs (v1/v2) and in-core GitHub App / OAuth2 connections running inside your boundary.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <form action="https://github.com/settings/apps/new" method="post" target="_blank" rel="noreferrer">
            <input type="hidden" name="manifest" value={buildGitHubAppManifest(origin)} />
            <button
              type="submit"
              className="inline-flex items-center gap-1.5 rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-muted"
            >
              <ExternalLink className="h-3.5 w-3.5" />
              Create GitHub App
            </button>
          </form>
          <button
            type="button"
            onClick={() => setShowEditor((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:opacity-90"
          >
            <Plus className="h-3.5 w-3.5" />
            {showEditor ? 'Close Editor' : 'Install Pack'}
          </button>
        </div>
      </div>

      {statusMsg && (
        <div role="status" className="rounded-md bg-muted px-3 py-2 text-xs text-foreground">
          {statusMsg}
        </div>
      )}

      {/* Plane 1 direct connections with 4-state health */}
      <div className="space-y-2">
        <h3 className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
          In-Core Connections ({connections.length})
        </h3>
        {connections.length === 0 ? (
          <p className="text-xs text-muted-foreground">
            No GitHub App, OAuth2 PKCE, or API key credentials configured yet.
          </p>
        ) : (
          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
            {connections.map((conn) => {
              const badge = HEALTH_BADGE[conn.health] ?? HEALTH_BADGE.needs_test
              return (
                <div key={conn.id} className="flex items-center justify-between rounded-lg border border-border px-3 py-2">
                  <div className="min-w-0">
                    <div className="truncate text-sm font-medium">{conn.name}</div>
                    <div className="text-[11px] text-muted-foreground">{conn.driver_label}</div>
                  </div>
                  <span className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium ${badge.cls}`}>
                    {conn.health === 'connected' ? <CheckCircle2 className="h-3 w-3" /> : <AlertTriangle className="h-3 w-3" />}
                    {badge.label}
                  </span>
                </div>
              )
            })}
          </div>
        )}
      </div>

      {/* Starter packs */}
      {starters.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="text-muted-foreground">Starters:</span>
          {starters.map((s) => (
            <button
              key={s.id}
              type="button"
              onClick={() => handleLoadStarter(s)}
              className="rounded-full border border-border px-2.5 py-0.5 hover:bg-muted"
            >
              Load {s.title}
            </button>
          ))}
        </div>
      )}

      {/* Pack JSON editor */}
      {showEditor && (
        <div className="space-y-3 rounded-lg border border-border bg-background p-4">
          <div className="grid gap-3 sm:grid-cols-2">
            <label className="space-y-1 text-xs">
              <span className="font-medium">Connection Credential</span>
              <select
                aria-label="Connection Credential"
                value={selectedCredId}
                onChange={(e) => setSelectedCredId(e.target.value)}
                className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
              >
                <option value="">Select a credential…</option>
                {connections.map((c) => (
                  <option key={c.id} value={String(c.id)}>
                    {c.name} ({c.driver})
                  </option>
                ))}
              </select>
            </label>
            <label className="space-y-1 text-xs">
              <span className="font-medium">Assigned Agent IDs (comma-separated)</span>
              <input
                type="text"
                value={agentIdsInput}
                onChange={(e) => setAgentIdsInput(e.target.value)}
                placeholder="e.g. 1, 2"
                className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
              />
            </label>
          </div>
          <label className="block space-y-1 text-xs">
            <span className="font-medium">Pack JSON (v1 or v2)</span>
            <textarea
              aria-label="Pack JSON"
              rows={8}
              value={packJson}
              onChange={(e) => setPackJson(e.target.value)}
              placeholder='{"schema": "automatos-partner-pack/v2", ...}'
              className="w-full rounded-md border border-border bg-background p-2 font-mono text-xs"
            />
          </label>
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleInstall()}
            className="rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground disabled:opacity-50"
          >
            {busy ? 'Saving…' : 'Save & Install Pack'}
          </button>
        </div>
      )}

      {/* Installed packs */}
      <div className="space-y-2">
        <h3 className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
          Installed Packs ({packs.length})
        </h3>
        {packs.length === 0 ? (
          <p className="text-xs text-muted-foreground">No custom connector packs installed yet.</p>
        ) : (
          <div className="space-y-2">
            {packs.map((pack) => (
              <div key={pack.name} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border px-3 py-2.5">
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-medium">{pack.title}</span>
                    <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px]">
                      {pack.schema?.endsWith('/v2') ? 'v2' : 'v1'} · {pack.auth_driver || 'generic_api'}
                    </span>
                  </div>
                  <div className="text-xs text-muted-foreground">
                    {pack.tools.length} tool(s) · {pack.agents.length} agent(s) assigned
                  </div>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleDryRun(pack)}
                    className="inline-flex items-center gap-1 rounded-md border border-border px-2.5 py-1 text-xs hover:bg-muted"
                  >
                    <Play className="h-3 w-3" />
                    Dry-run Read
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleRemove(pack.name)}
                    aria-label={`Remove ${pack.name}`}
                    className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs text-rose-600 hover:bg-rose-500/10"
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {dryRunOutput && (
        <pre className="max-h-60 overflow-auto rounded-lg border border-border bg-muted/50 p-3 font-mono text-[11px] whitespace-pre-wrap">
          {dryRunOutput}
        </pre>
      )}
    </section>
  )
}
