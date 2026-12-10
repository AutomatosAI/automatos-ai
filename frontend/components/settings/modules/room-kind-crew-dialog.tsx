'use client'

/**
 * PRD-297 Wave 3 (US-301, §5.6, D2/D4) — edit a module room kind's workspace crew.
 *
 * Clearly communicates D4:
 * - Adding an agent to a room kind's crew also grants it permission to work with the module in the same step.
 * - Removing an agent from the crew leaves its module grant intact by default, and offers a checkbox to end that
 *   grant in the same save (`revoke_module_agent_ids`).
 * - When a newer module package changed its suggested crew, displays a banner with "Use updated suggestion".
 */
import { useEffect, useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { AlertTriangle, RotateCcw } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { useResetRoomKindCrew, useRoomKindCrew, useUpdateRoomKindCrew } from '@/hooks/use-room-crews'
import { apiClient } from '@/lib/api-client'
import { roomErrorMessage } from '@/lib/rooms/errors'

interface WorkspaceAgentOption {
  readonly id: number
  readonly name: string
  readonly purpose: string | null
  readonly status?: string
  readonly runtime?: string
  readonly hasExplicitGrant: boolean
}

interface RawAgentRow {
  readonly id: number | string
  readonly name?: string | null
  readonly job_title?: string | null
  readonly description?: string | null
  readonly status?: string | null
  readonly configuration?: { readonly modules?: readonly string[]; readonly runtime?: string } | null
}

export interface RoomKindCrewDialogProps {
  readonly open: boolean
  readonly onOpenChange: (open: boolean) => void
  readonly workspaceId: string | null
  readonly moduleId: string
  readonly moduleName: string
  readonly kindName: string
  readonly kindLabel: string
}

function normalizeAgents(rows: readonly RawAgentRow[], moduleId: string): readonly WorkspaceAgentOption[] {
  return rows.flatMap((row) => {
    const id = typeof row.id === 'number' ? row.id : Number.parseInt(row.id, 10)
    const name = row.name?.trim() ?? ''
    if (!Number.isInteger(id) || id <= 0 || !name) return []
    if (row.status !== undefined && row.status !== null && row.status !== 'active') return []
    if (row.configuration?.runtime === 'cli') return []
    const purpose = row.job_title?.trim() || row.description?.trim() || null
    const rawModules = row.configuration?.modules
    const modules = Array.isArray(rawModules) ? rawModules : []
    return [
      {
        id,
        name,
        purpose,
        status: row.status ?? undefined,
        runtime: row.configuration?.runtime,
        hasExplicitGrant: modules.includes(moduleId),
      },
    ]
  })
}

export function RoomKindCrewDialog({
  open,
  onOpenChange,
  workspaceId,
  moduleId,
  moduleName,
  kindName,
  kindLabel,
}: RoomKindCrewDialogProps) {
  const crewQuery = useRoomKindCrew(workspaceId, moduleId, kindName, open)
  const agentsQuery = useQuery<readonly WorkspaceAgentOption[]>({
    queryKey: ['rooms', 'crew-agents', workspaceId ?? '', moduleId],
    queryFn: async () => normalizeAgents((await apiClient.getAgents(0, 100)) as RawAgentRow[], moduleId),
    enabled: open && Boolean(workspaceId),
    staleTime: 30_000,
    retry: false,
  })
  const updateCrew = useUpdateRoomKindCrew(workspaceId)
  const resetCrew = useResetRoomKindCrew(workspaceId)

  const [selectedIds, setSelectedIds] = useState<readonly number[]>([])
  const [includeAuto, setIncludeAuto] = useState(true)
  const [revokeIds, setRevokeIds] = useState<readonly number[]>([])
  const [error, setError] = useState<string | null>(null)

  const detail = crewQuery.data

  useEffect(() => {
    if (!open || !detail) return
    setSelectedIds(detail.agent_ids)
    setIncludeAuto(detail.include_auto)
    setRevokeIds([])
    setError(null)
  }, [open, detail])

  const initialRemovableWithGrant = useMemo(() => {
    if (!detail) return []
    return detail.crew.filter(
      (member) => !member.is_auto && !member.is_module_agent && member.has_explicit_grant,
    )
  }, [detail])

  const removedWithGrant = useMemo(() => {
    const selectedSet = new Set(selectedIds)
    return initialRemovableWithGrant.filter((member) => !selectedSet.has(member.id))
  }, [initialRemovableWithGrant, selectedIds])

  const allAgents = useMemo(() => {
    const fromWorkspace = agentsQuery.data ?? []
    const byId = new Map<number, WorkspaceAgentOption>()
    for (const agent of fromWorkspace) byId.set(agent.id, agent)
    for (const member of detail?.crew ?? []) {
      if (member.is_auto) continue
      if (!byId.has(member.id)) {
        byId.set(member.id, {
          id: member.id,
          name: member.name,
          purpose: member.purpose,
          hasExplicitGrant: Boolean(member.has_explicit_grant),
        })
      }
    }
    return Array.from(byId.values())
  }, [agentsQuery.data, detail])

  const maxAgents = detail?.max_agents ?? 10
  const totalSelected = selectedIds.length + (includeAuto ? 1 : 0)
  const overLimit = totalSelected > maxAgents

  const toggleAgent = (agentId: number, checked: boolean) => {
    setSelectedIds((current) =>
      checked ? [...current.filter((id) => id !== agentId), agentId] : current.filter((id) => id !== agentId),
    )
    if (checked) {
      setRevokeIds((current) => current.filter((id) => id !== agentId))
    }
  }

  const toggleRevoke = (agentId: number, checked: boolean) => {
    setRevokeIds((current) =>
      checked ? [...current.filter((id) => id !== agentId), agentId] : current.filter((id) => id !== agentId),
    )
  }

  const handleSave = async () => {
    if (overLimit || updateCrew.isLoading) return
    setError(null)
    try {
      const removedGrantIds = new Set(removedWithGrant.map((m) => m.id))
      await updateCrew.mutateAsync({
        moduleId,
        kindName,
        body: {
          agent_ids: selectedIds,
          include_auto: includeAuto,
          revoke_module_agent_ids: revokeIds.filter((id) => removedGrantIds.has(id)),
        },
      })
      onOpenChange(false)
    } catch (failure) {
      setError(roomErrorMessage(failure, 'The room crew could not be saved.'))
    }
  }

  const handleReset = async () => {
    if (resetCrew.isLoading) return
    setError(null)
    try {
      await resetCrew.mutateAsync({ moduleId, kindName })
      onOpenChange(false)
    } catch (failure) {
      setError(roomErrorMessage(failure, 'The room crew could not be reset.'))
    }
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-lg" data-testid="room-kind-crew-dialog">
        <DialogHeader>
          <DialogTitle>Edit crew — {kindLabel}</DialogTitle>
          <DialogDescription>
            Choose which workspace agents join a new {kindLabel} room from {moduleName}.
          </DialogDescription>
        </DialogHeader>

        {crewQuery.isLoading ? (
          <p className="text-sm text-muted-foreground">Loading crew…</p>
        ) : crewQuery.error ? (
          <p role="alert" className="text-sm text-destructive">
            {roomErrorMessage(crewQuery.error, 'Could not load this room kind’s crew.')}
          </p>
        ) : detail ? (
          <div className="space-y-4">
            {detail.suggestion_changed && (
              <div
                className="flex flex-col gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-foreground"
                data-testid="crew-suggestion-changed-banner"
              >
                <div className="flex items-start gap-2">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" aria-hidden="true" />
                  <p className="m-0">
                    A newer version of {moduleName} updated its suggested crew for {kindLabel}. Your workspace’s crew was kept.
                  </p>
                </div>
                <div>
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    onClick={() => void handleReset()}
                    disabled={resetCrew.isLoading}
                  >
                    Use updated suggestion
                  </Button>
                </div>
              </div>
            )}

            <p className="rounded-md bg-muted/60 px-3 py-2 text-xs text-muted-foreground" data-testid="crew-d4-notice">
              Adding an agent to this crew also grants it access to work with {moduleName} in the same step.
            </p>

            <div className="flex items-center justify-between rounded-lg border border-border px-3 py-2">
              <div className="flex items-center gap-2">
                <Checkbox
                  id="crew-include-auto"
                  checked={includeAuto}
                  onCheckedChange={(checked) => setIncludeAuto(checked === true)}
                />
                <label htmlFor="crew-include-auto" className="text-sm font-medium text-foreground">
                  Include Auto
                </label>
              </div>
              <span className="text-xs text-muted-foreground">
                {totalSelected} / {maxAgents} agents
              </span>
            </div>

            <fieldset className="space-y-1.5">
              <legend className="text-sm font-medium text-foreground">Workspace agents</legend>
              {agentsQuery.isLoading ? (
                <p className="text-xs text-muted-foreground">Loading workspace agents…</p>
              ) : allAgents.length === 0 ? (
                <p className="text-xs text-muted-foreground">No active agents available in this workspace.</p>
              ) : (
                <ul className="max-h-52 space-y-1.5 overflow-y-auto rounded-lg border border-border p-2.5">
                  {allAgents.map((agent) => {
                    const checked = selectedIds.includes(agent.id)
                    const checkboxId = `crew-agent-${agent.id}`
                    return (
                      <li key={agent.id} className="flex items-start gap-2">
                        <Checkbox
                          id={checkboxId}
                          checked={checked}
                          onCheckedChange={(on) => toggleAgent(agent.id, on === true)}
                        />
                        <label htmlFor={checkboxId} className="min-w-0 flex-1 cursor-pointer text-sm leading-tight">
                          <span className="font-medium text-foreground">{agent.name}</span>
                          {agent.purpose && (
                            <span className="block truncate text-xs text-muted-foreground">{agent.purpose}</span>
                          )}
                        </label>
                      </li>
                    )
                  })}
                </ul>
              )}
            </fieldset>

            {removedWithGrant.length > 0 && (
              <div
                className="space-y-2 rounded-lg border border-border bg-muted/40 p-3"
                data-testid="crew-removed-still-working-with"
              >
                <p className="text-xs font-medium text-foreground">
                  Removed from this crew — still works with {moduleName}:
                </p>
                <p className="text-xs text-muted-foreground">
                  Taking an agent out of a crew leaves its access to {moduleName} intact. Tick below to remove that grant in the same step.
                </p>
                <ul className="space-y-1.5">
                  {removedWithGrant.map((member) => {
                    const revokeId = `crew-revoke-${member.id}`
                    return (
                      <li key={member.id} className="flex items-center gap-2">
                        <Checkbox
                          id={revokeId}
                          checked={revokeIds.includes(member.id)}
                          onCheckedChange={(on) => toggleRevoke(member.id, on === true)}
                        />
                        <label htmlFor={revokeId} className="cursor-pointer text-xs text-foreground">
                          Also stop {member.name} from working with {moduleName}
                        </label>
                      </li>
                    )
                  })}
                </ul>
              </div>
            )}

            {overLimit && (
              <p role="alert" className="text-xs text-destructive">
                A room crew holds at most {maxAgents} agents (including Auto).
              </p>
            )}
            {error && (
              <p role="alert" className="text-sm text-destructive">
                {error}
              </p>
            )}
          </div>
        ) : null}

        <DialogFooter className="flex-wrap justify-between gap-2 sm:justify-between">
          <div>
            {detail?.is_custom_crew && (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                onClick={() => void handleReset()}
                disabled={resetCrew.isLoading || updateCrew.isLoading}
              >
                <RotateCcw className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
                Reset to module suggestion
              </Button>
            )}
          </div>
          <div className="flex items-center gap-2">
            <Button type="button" variant="outline" onClick={() => onOpenChange(false)}>
              Cancel
            </Button>
            <Button
              type="button"
              onClick={() => void handleSave()}
              disabled={!detail || overLimit || updateCrew.isLoading}
            >
              {updateCrew.isLoading ? 'Saving…' : 'Save crew'}
            </Button>
          </div>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
