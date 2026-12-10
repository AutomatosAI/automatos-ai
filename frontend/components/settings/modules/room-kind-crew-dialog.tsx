'use client'

/**
 * PRD-297 Wave 3 (US-301, §5.6, D2/D4) — edit a module room kind's workspace crew.
 */
import { useEffect, useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Checkbox } from '@/components/ui/checkbox'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { useResetRoomKindCrew, useRoomKindCrew, useUpdateRoomKindCrew } from '@/hooks/use-room-crews'
import { apiClient } from '@/lib/api-client'
import { roomErrorMessage } from '@/lib/rooms/errors'
import type { RoomKindCrewDetail } from '@/lib/rooms/types'
import {
  CrewAgentsFieldset,
  CrewDialogFooter,
  RemovedGrantsSection,
  StaleCrewNotice,
  SuggestionChangedBanner,
  type WorkspaceAgentOption,
} from './room-kind-crew-parts'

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
    const modules = Array.isArray(row.configuration?.modules) ? row.configuration.modules : []
    return [{ id, name, purpose, status: row.status ?? undefined, runtime: row.configuration?.runtime, hasExplicitGrant: modules.includes(moduleId) }]
  })
}

function mergeAgents(workspaceAgents: readonly WorkspaceAgentOption[], detail: RoomKindCrewDetail | undefined) {
  const byId = new Map<number, WorkspaceAgentOption>(workspaceAgents.map((a) => [a.id, a]))
  for (const member of detail?.crew ?? []) {
    if (!member.is_auto && !byId.has(member.id)) {
      byId.set(member.id, { id: member.id, name: member.name, purpose: member.purpose, hasExplicitGrant: Boolean(member.has_explicit_grant) })
    }
  }
  return Array.from(byId.values())
}

function useCrewSelection(open: boolean, detail: RoomKindCrewDetail | undefined) {
  const [selectedIds, setSelectedIds] = useState<readonly number[]>([])
  const [includeAuto, setIncludeAuto] = useState(true)
  const [revokeIds, setRevokeIds] = useState<readonly number[]>([])
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!open || !detail) return
    // Seed from eligible active crew members so stale/deleted saved ids never trap a save.
    setSelectedIds(detail.crew.filter((m) => !m.is_auto).map((m) => m.id))
    setIncludeAuto(detail.include_auto)
    setRevokeIds([])
    setError(null)
  }, [open, detail])

  const toggleAgent = (id: number, checked: boolean) => {
    setSelectedIds((cur) => (checked ? [...cur.filter((x) => x !== id), id] : cur.filter((x) => x !== id)))
    if (checked) setRevokeIds((cur) => cur.filter((x) => x !== id))
  }
  const toggleRevoke = (id: number, checked: boolean) => {
    setRevokeIds((cur) => (checked ? [...cur.filter((x) => x !== id), id] : cur.filter((x) => x !== id)))
  }
  return { selectedIds, includeAuto, setIncludeAuto, revokeIds, error, setError, toggleAgent, toggleRevoke }
}

function CrewDialogBody(props: {
  readonly detail: RoomKindCrewDetail
  readonly moduleName: string
  readonly kindLabel: string
  readonly agentsLoading: boolean
  readonly allAgents: readonly WorkspaceAgentOption[]
  readonly sel: ReturnType<typeof useCrewSelection>
  readonly resetting: boolean
  readonly onReset: () => void
}) {
  const { detail, moduleName, kindLabel, agentsLoading, allAgents, sel, resetting, onReset } = props
  const maxAgents = detail.max_agents ?? 10
  const totalSelected = sel.selectedIds.length + (sel.includeAuto ? 1 : 0)
  const overLimit = totalSelected > maxAgents
  const removedWithGrant = useMemo(() => {
    const selectedSet = new Set(sel.selectedIds)
    return detail.crew.filter((m) => !m.is_auto && !m.is_module_agent && m.has_explicit_grant && !selectedSet.has(m.id))
  }, [detail.crew, sel.selectedIds])

  return (
    <div className="space-y-4">
      {detail.suggestion_changed && <SuggestionChangedBanner moduleName={moduleName} kindLabel={kindLabel} busy={resetting} onReset={onReset} />}
      <p className="rounded-md bg-muted/60 px-3 py-2 text-xs text-muted-foreground" data-testid="crew-d4-notice">
        Adding an agent to this crew also grants it access to work with {moduleName} in the same step.
      </p>
      <div className="flex items-center justify-between rounded-lg border border-border px-3 py-2">
        <div className="flex items-center gap-2">
          <Checkbox id="crew-include-auto" checked={sel.includeAuto} onCheckedChange={(c) => sel.setIncludeAuto(c === true)} />
          <label htmlFor="crew-include-auto" className="text-sm font-medium text-foreground">Include Auto</label>
        </div>
        <span className="text-xs text-muted-foreground">{totalSelected} / {maxAgents} agents</span>
      </div>
      <CrewAgentsFieldset loading={agentsLoading} allAgents={allAgents} selectedIds={sel.selectedIds} onToggle={sel.toggleAgent} />
      <StaleCrewNotice leftOut={detail.left_out} />
      <RemovedGrantsSection moduleName={moduleName} removedWithGrant={removedWithGrant} revokeIds={sel.revokeIds} onToggleRevoke={sel.toggleRevoke} />
      {overLimit && <p role="alert" className="text-xs text-destructive">A room crew holds at most {maxAgents} agents (including Auto).</p>}
      {sel.error && <p role="alert" className="text-sm text-destructive">{sel.error}</p>}
    </div>
  )
}

export function RoomKindCrewDialog({ open, onOpenChange, workspaceId, moduleId, moduleName, kindName, kindLabel }: RoomKindCrewDialogProps) {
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
  const detail = crewQuery.data
  const sel = useCrewSelection(open, detail)
  const allAgents = useMemo(() => mergeAgents(agentsQuery.data ?? [], detail), [agentsQuery.data, detail])
  const overLimit = sel.selectedIds.length + (sel.includeAuto ? 1 : 0) > (detail?.max_agents ?? 10)

  const handleSave = async () => {
    if (!detail || overLimit || updateCrew.isLoading) return
    sel.setError(null)
    try {
      const selectedSet = new Set(sel.selectedIds)
      const removable = new Set(detail.crew.filter((m) => !m.is_auto && !m.is_module_agent && m.has_explicit_grant && !selectedSet.has(m.id)).map((m) => m.id))
      await updateCrew.mutateAsync({
        moduleId, kindName,
        body: { agent_ids: sel.selectedIds, include_auto: sel.includeAuto, revoke_module_agent_ids: sel.revokeIds.filter((id) => removable.has(id)) },
      })
      onOpenChange(false)
    } catch (failure) {
      sel.setError(roomErrorMessage(failure, 'The room crew could not be saved.'))
    }
  }

  const handleReset = async () => {
    if (resetCrew.isLoading) return
    sel.setError(null)
    try {
      await resetCrew.mutateAsync({ moduleId, kindName })
      onOpenChange(false)
    } catch (failure) {
      sel.setError(roomErrorMessage(failure, 'The room crew could not be reset.'))
    }
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-lg" data-testid="room-kind-crew-dialog">
        <DialogHeader>
          <DialogTitle>Edit crew — {kindLabel}</DialogTitle>
          <DialogDescription>Choose which workspace agents join a new {kindLabel} room from {moduleName}.</DialogDescription>
        </DialogHeader>
        {crewQuery.isLoading ? (
          <p className="text-sm text-muted-foreground">Loading crew…</p>
        ) : crewQuery.error ? (
          <p role="alert" className="text-sm text-destructive">{roomErrorMessage(crewQuery.error, 'Could not load this room kind’s crew.')}</p>
        ) : detail ? (
          <CrewDialogBody detail={detail} moduleName={moduleName} kindLabel={kindLabel} agentsLoading={agentsQuery.isLoading} allAgents={allAgents} sel={sel} resetting={resetCrew.isLoading} onReset={() => void handleReset()} />
        ) : null}
        <CrewDialogFooter isCustomCrew={Boolean(detail?.is_custom_crew)} canSave={Boolean(detail) && !overLimit} saving={updateCrew.isLoading} resetting={resetCrew.isLoading} onReset={() => void handleReset()} onCancel={() => onOpenChange(false)} onSave={() => void handleSave()} />
      </DialogContent>
    </Dialog>
  )
}
