'use client'

/**
 * PRD-318 US-302.2 — Post-connect prompt on `/tools`: "Which agents should use <App>?"
 * Agents that already can use the app (either because they inherit every connected app or already
 * have it assigned) are shown clearly as already having access so an owner never accidentally
 * narrows an every-app agent. Restricted ('selected') agents without the app can be ticked to grant.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { Check, Loader2 } from 'lucide-react'
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Dialog, DialogContent, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { agentQueryKeys } from '@/hooks/use-agent-api'
import { WORKSPACE_APPS_KEY } from '@/hooks/use-tools-api'
import { apiClient } from '@/lib/api-client'
import { stableToolId } from '@/lib/tools/stable-tool-id'
import { assignedToolIds } from '@/components/agents/tools-picker/agent-tool'
import type { AppView } from './app-view'

interface RawAgent {
  readonly id: number
  readonly name: string
  readonly status?: string | null
  readonly app_access_mode?: string
  readonly tools?: readonly { readonly id?: number; readonly name?: string }[]
}

interface AgentOption {
  readonly id: number
  readonly name: string
  readonly accessMode: 'all' | 'selected'
  readonly alreadyHas: boolean
  readonly existingToolIds: readonly number[]
}

const INACTIVE_STATUSES = new Set(['deleted', 'inactive', 'disabled', 'paused', 'suspended', 'archived'])

function extractRawAgents(raw: unknown): RawAgent[] {
  if (Array.isArray(raw)) return raw as RawAgent[]
  if (Array.isArray((raw as { items?: unknown } | null)?.items)) return (raw as { items: RawAgent[] }).items
  return []
}

function normalizeAgents(rows: readonly RawAgent[], appName: string, appAgents: readonly { readonly id: number }[]): AgentOption[] {
  const alreadyIds = new Set(appAgents.map((a) => a.id))
  const upper = appName.toUpperCase()
  return rows
    .filter((a) => typeof a?.id === 'number' && !INACTIVE_STATUSES.has((a.status ?? '').trim().toLowerCase()))
    .map((a) => {
      const existingToolIds = assignedToolIds(a)
      const mode: 'all' | 'selected' = a.app_access_mode === 'selected'
        ? 'selected'
        : a.app_access_mode === 'all'
          ? 'all'
          : existingToolIds.length > 0
            ? 'selected'
            : 'all'
      const hasByTool = (a.tools ?? []).some((t) => (t.name ?? '').toUpperCase() === upper)
      return {
        id: a.id,
        name: a.name || `Agent #${a.id}`,
        accessMode: mode,
        alreadyHas: mode === 'all' || alreadyIds.has(a.id) || hasByTool,
        existingToolIds,
      }
    })
    .sort((a, b) => a.name.localeCompare(b.name))
}

function AgentGrantRow({
  agent,
  checked,
  disabled,
  onToggle,
}: {
  readonly agent: AgentOption
  readonly checked: boolean
  readonly disabled: boolean
  readonly onToggle: (id: number) => void
}) {
  if (agent.alreadyHas) {
    return (
      <li
        data-testid={`post-connect-agent-${agent.id}`}
        className="flex items-center justify-between gap-2 rounded-md border border-border/50 bg-muted/30 px-3 py-2 text-xs"
      >
        <span className="flex items-center gap-2 font-medium text-foreground">
          <Check className="h-3.5 w-3.5 text-success" aria-hidden="true" />
          {agent.name}
        </span>
        <span className="text-muted-foreground">
          {agent.accessMode === 'all' ? 'Already can use it (uses every connected app)' : 'Already has access'}
        </span>
      </li>
    )
  }
  return (
    <li data-testid={`post-connect-agent-${agent.id}`}>
      <label className="flex cursor-pointer items-center justify-between gap-2 rounded-md border border-border/50 px-3 py-2 text-xs hover:bg-muted/30">
        <span className="flex items-center gap-2 font-medium text-foreground">
          <Checkbox checked={checked} disabled={disabled} onCheckedChange={() => onToggle(agent.id)} aria-label={agent.name} />
          {agent.name}
        </span>
        <span className="text-muted-foreground">Restricted to ticked apps</span>
      </label>
    </li>
  )
}

function AgentsDialogBody({
  loading,
  loadError,
  onRetry,
  agents,
  ticked,
  saving,
  onToggle,
}: {
  readonly loading: boolean
  readonly loadError: boolean
  readonly onRetry: () => void
  readonly agents: readonly AgentOption[]
  readonly ticked: readonly number[]
  readonly saving: boolean
  readonly onToggle: (id: number) => void
}) {
  if (loading) {
    return (
      <div className="flex items-center gap-2 text-xs text-muted-foreground">
        <Loader2 className="h-3.5 w-3.5 animate-spin" />
        Loading workspace agents…
      </div>
    )
  }
  if (loadError) {
    return (
      <div className="flex items-center justify-between gap-3 rounded-md border border-destructive/30 bg-destructive/5 px-3 py-2 text-xs" data-testid="post-connect-agents-error">
        <span className="text-destructive">Workspace agents could not be loaded.</span>
        <Button type="button" variant="outline" size="sm" onClick={onRetry}>Try again</Button>
      </div>
    )
  }
  if (agents.length === 0) {
    return <p className="text-xs text-muted-foreground">No active agents in this workspace yet.</p>
  }
  return (
    <ul className="m-0 max-h-64 list-none space-y-2 overflow-y-auto p-0">
      {agents.map((agent) => (
        <AgentGrantRow key={agent.id} agent={agent} checked={ticked.includes(agent.id)} disabled={saving} onToggle={onToggle} />
      ))}
    </ul>
  )
}

export interface PostConnectAgentsDialogProps {
  readonly target: { readonly appName: string; readonly label: string } | null
  readonly connectedApp: AppView | undefined
  readonly onClose: () => void
}

export function PostConnectAgentsDialog({ target, connectedApp, onClose }: PostConnectAgentsDialogProps) {
  const queryClient = useQueryClient()
  const [rawAgents, setRawAgents] = useState<RawAgent[]>([])
  const [loading, setLoading] = useState(false)
  const [loadError, setLoadError] = useState(false)
  const [ticked, setTicked] = useState<number[]>([])
  const [saving, setSaving] = useState(false)
  const [reloadKey, setReloadKey] = useState(0)
  const targetAppName = target?.appName ?? null

  useEffect(() => {
    if (!targetAppName) return
    let active = true
    setLoading(true)
    setLoadError(false)
    const load = typeof apiClient.getAgents === 'function'
      ? apiClient.getAgents(0, 100, { includeWorkspaceSystem: true })
      : Promise.resolve([])
    void load
      .then((res) => { if (active) setRawAgents(extractRawAgents(res)) })
      .catch(() => { if (active) { setRawAgents([]); setLoadError(true) } })
      .finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [targetAppName, reloadKey])

  useEffect(() => { setTicked([]) }, [targetAppName])

  const retry = useCallback(() => setReloadKey((k) => k + 1), [])
  const agents = useMemo(
    () => (targetAppName ? normalizeAgents(rawAgents, targetAppName, connectedApp?.agents ?? []) : []),
    [rawAgents, targetAppName, connectedApp?.agents],
  )

  if (!target) return null

  const toggle = (id: number) => setTicked((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]))
  const appId = connectedApp?.id ?? stableToolId(target.appName.toUpperCase())

  const handleGrant = async () => {
    if (ticked.length === 0) { onClose(); return }
    setSaving(true)
    try {
      const selected = agents.filter((a) => ticked.includes(a.id) && !a.alreadyHas)
      await Promise.all(selected.map((agent) => apiClient.updateAgent(String(agent.id), {
        app_access_mode: 'selected',
        tool_ids: Array.from(new Set([...agent.existingToolIds, appId])),
      })))
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: WORKSPACE_APPS_KEY }),
        queryClient.invalidateQueries({ queryKey: agentQueryKeys.agents }),
      ])
      toast.success(`Granted ${target.label} to ${selected.map((a) => a.name).join(', ')}.`)
      onClose()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : `Could not update agent access for ${target.label}.`)
    } finally {
      setSaving(false)
    }
  }

  return (
    <Dialog open onOpenChange={(next) => !next && !saving && onClose()}>
      <DialogContent size="sm" data-testid="post-connect-agents-dialog">
        <DialogHeader>
          <DialogTitle>Which agents should use {target.label}?</DialogTitle>
        </DialogHeader>
        <div className="space-y-3 py-2">
          <AgentsDialogBody
            loading={loading} loadError={loadError} onRetry={retry}
            agents={agents} ticked={ticked} saving={saving} onToggle={toggle}
          />
        </div>
        <div className="flex justify-end gap-2 border-t border-border/40 pt-3">
          <Button type="button" variant="outline" size="sm" onClick={onClose} disabled={saving}>Done</Button>
          {ticked.length > 0 && (
            <Button type="button" size="sm" onClick={() => void handleGrant()} disabled={saving}>
              {saving ? 'Saving…' : `Grant to ${ticked.length} agent${ticked.length === 1 ? '' : 's'}`}
            </Button>
          )}
        </div>
      </DialogContent>
    </Dialog>
  )
}
