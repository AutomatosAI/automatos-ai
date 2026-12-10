'use client'

/**
 * PRD-297 Wave 3 (US-301, §5.6, D2/D4) — subcomponents for `RoomKindCrewDialog`.
 */
import { AlertTriangle, RotateCcw } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { DialogFooter } from '@/components/ui/dialog'
import type { RoomKindCrewDetail, RoomKindCrewMember } from '@/lib/rooms/types'

export interface WorkspaceAgentOption {
  readonly id: number
  readonly name: string
  readonly purpose: string | null
  readonly status?: string
  readonly runtime?: string
  readonly hasExplicitGrant: boolean
}

export function SuggestionChangedBanner({
  moduleName,
  kindLabel,
  busy,
  onReset,
}: {
  readonly moduleName: string
  readonly kindLabel: string
  readonly busy: boolean
  readonly onReset: () => void
}) {
  return (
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
        <Button type="button" size="sm" variant="outline" onClick={onReset} disabled={busy}>
          Use updated suggestion
        </Button>
      </div>
    </div>
  )
}

export function CrewAgentsFieldset({
  loading,
  allAgents,
  selectedIds,
  onToggle,
}: {
  readonly loading: boolean
  readonly allAgents: readonly WorkspaceAgentOption[]
  readonly selectedIds: readonly number[]
  readonly onToggle: (id: number, checked: boolean) => void
}) {
  return (
    <fieldset className="space-y-1.5">
      <legend className="text-sm font-medium text-foreground">Workspace agents</legend>
      {loading ? (
        <p className="text-xs text-muted-foreground">Loading workspace agents…</p>
      ) : allAgents.length === 0 ? (
        <p className="text-xs text-muted-foreground">No active agents available in this workspace.</p>
      ) : (
        <ul className="max-h-52 space-y-1.5 overflow-y-auto rounded-lg border border-border p-2.5">
          {allAgents.map((agent) => {
            const checkboxId = `crew-agent-${agent.id}`
            return (
              <li key={agent.id} className="flex items-start gap-2">
                <Checkbox id={checkboxId} checked={selectedIds.includes(agent.id)} onCheckedChange={(on) => onToggle(agent.id, on === true)} />
                <label htmlFor={checkboxId} className="min-w-0 flex-1 cursor-pointer text-sm leading-tight">
                  <span className="font-medium text-foreground">{agent.name}</span>
                  {agent.purpose && <span className="block truncate text-xs text-muted-foreground">{agent.purpose}</span>}
                </label>
              </li>
            )
          })}
        </ul>
      )}
    </fieldset>
  )
}

export function RemovedGrantsSection({
  moduleName,
  removedWithGrant,
  revokeIds,
  onToggleRevoke,
}: {
  readonly moduleName: string
  readonly removedWithGrant: readonly RoomKindCrewMember[]
  readonly revokeIds: readonly number[]
  readonly onToggleRevoke: (id: number, checked: boolean) => void
}) {
  if (removedWithGrant.length === 0) return null
  return (
    <div className="space-y-2 rounded-lg border border-border bg-muted/40 p-3" data-testid="crew-removed-still-working-with">
      <p className="text-xs font-medium text-foreground">Removed from this crew — still works with {moduleName}:</p>
      <p className="text-xs text-muted-foreground">
        Taking an agent out of a crew leaves its access to {moduleName} intact. Tick below to remove that grant in the same step.
      </p>
      <ul className="space-y-1.5">
        {removedWithGrant.map((member) => {
          const revokeId = `crew-revoke-${member.id}`
          return (
            <li key={member.id} className="flex items-center gap-2">
              <Checkbox id={revokeId} checked={revokeIds.includes(member.id)} onCheckedChange={(on) => onToggleRevoke(member.id, on === true)} />
              <label htmlFor={revokeId} className="cursor-pointer text-xs text-foreground">
                Also stop {member.name} from working with {moduleName}
              </label>
            </li>
          )
        })}
      </ul>
    </div>
  )
}

export function StaleCrewNotice({ leftOut }: { readonly leftOut: RoomKindCrewDetail['left_out'] }) {
  if (!leftOut || leftOut.length === 0) return null
  return (
    <div className="rounded-md border border-border/60 bg-muted/30 px-3 py-2 text-xs text-muted-foreground" data-testid="crew-left-out-notice">
      <p className="font-medium text-foreground">Unavailable saved members (will be dropped on save):</p>
      <ul className="mt-1 list-disc pl-4">
        {leftOut.map((item) => (
          <li key={`${item.name}-${item.reason}`}>
            {item.name} — {item.reason}
          </li>
        ))}
      </ul>
    </div>
  )
}

export function CrewDialogFooter({
  isCustomCrew,
  canSave,
  saving,
  resetting,
  onReset,
  onCancel,
  onSave,
}: {
  readonly isCustomCrew: boolean
  readonly canSave: boolean
  readonly saving: boolean
  readonly resetting: boolean
  readonly onReset: () => void
  readonly onCancel: () => void
  readonly onSave: () => void
}) {
  return (
    <DialogFooter className="flex-wrap justify-between gap-2 sm:justify-between">
      <div>
        {isCustomCrew && (
          <Button type="button" variant="ghost" size="sm" onClick={onReset} disabled={resetting || saving}>
            <RotateCcw className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
            Reset to module suggestion
          </Button>
        )}
      </div>
      <div className="flex items-center gap-2">
        <Button type="button" variant="outline" onClick={onCancel}>Cancel</Button>
        <Button type="button" onClick={onSave} disabled={!canSave || saving}>
          {saving ? 'Saving…' : 'Save crew'}
        </Button>
      </div>
    </DialogFooter>
  )
}
