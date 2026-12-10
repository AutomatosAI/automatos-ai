'use client'

/**
 * PRD-297 Wave 3 (US-301, §5.6) — a module's room kinds and their workspace crews on the Modules screen.
 *
 * Shown to workspace managers (`!readOnly`) when the module is on and brings a `rooms` part.
 * Lists each kind with its effective crew, flags when a newer package updated its suggested crew
 * (`suggestion_changed`) with a one-click "Use updated suggestion" action, and opens `RoomKindCrewDialog`
 * to customize the crew.
 */
import { useState } from 'react'
import { AlertTriangle, Users } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { useWorkspace } from '@/components/workspace-provider'
import { useModuleRoomKinds, useResetRoomKindCrew } from '@/hooks/use-room-crews'
import type { ModuleRow } from '@/lib/modules/types'
import type { RoomKindOption } from '@/lib/rooms/types'
import { RoomKindCrewDialog } from './room-kind-crew-dialog'

export function moduleHasRoomsPart(row: ModuleRow): boolean {
  return row.parts.some((part) => part.socket === 'rooms' && part.left_out_for === null)
}

function kindShortName(option: RoomKindOption): string {
  const slash = option.name.indexOf('/')
  return slash >= 0 ? option.name.slice(slash + 1) : option.name
}

export interface ModuleRoomCrewsProps {
  readonly row: ModuleRow
}

export function ModuleRoomCrews({ row }: ModuleRoomCrewsProps) {
  const workspaceId = useWorkspace().workspace?.id ?? null
  const kindsQuery = useModuleRoomKinds(workspaceId, row.id, row.state === 'on')
  const resetCrew = useResetRoomKindCrew(workspaceId)
  const [editing, setEditing] = useState<RoomKindOption | null>(null)

  if (kindsQuery.isLoading) {
    return <p className="py-3 text-sm text-muted-foreground">Loading room crews…</p>
  }
  const kinds = kindsQuery.data ?? []
  if (kinds.length === 0) {
    return <p className="py-3 text-sm text-muted-foreground">This module currently offers no room kinds.</p>
  }

  return (
    <div className="divide-y divide-border/60" data-testid="module-room-crews">
      {kinds.map((kind) => {
        const shortName = kindShortName(kind)
        const crew = kind.crew ?? []
        return (
          <div key={kind.name} className="space-y-2 py-3" data-testid={`module-room-kind-${shortName}`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Users className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
                <span className="text-sm font-medium text-foreground">{kind.label}</span>
                <span className="rounded bg-muted px-1.5 py-0.5 text-[11px] text-muted-foreground">
                  {kind.is_custom_crew ? 'Custom crew' : 'Module suggestion'}
                </span>
              </div>
              <Button type="button" size="sm" variant="outline" onClick={() => setEditing(kind)}>
                Edit crew
              </Button>
            </div>

            {crew.length === 0 ? (
              <p className="text-xs text-muted-foreground">No active agents in this crew.</p>
            ) : (
              <ul className="space-y-1 pl-6 text-xs text-muted-foreground">
                {crew.map((member) => (
                  <li key={member.id}>
                    <span className="font-medium text-foreground">{member.name}</span>
                    {member.is_auto && <span className="ml-1 text-[11px]">(Auto)</span>}
                    {member.purpose && <span> — {member.purpose}</span>}
                  </li>
                ))}
              </ul>
            )}

            {kind.suggestion_changed && (
              <div
                className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs"
                data-testid={`module-room-kind-changed-${shortName}`}
              >
                <span className="flex items-center gap-1.5 text-foreground">
                  <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-600" aria-hidden="true" />
                  This module’s package updated its suggested crew. Your workspace’s crew was kept.
                </span>
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  className="h-7 text-xs"
                  disabled={resetCrew.isLoading}
                  onClick={() => resetCrew.mutate({ moduleId: row.id, kindName: shortName })}
                >
                  Use updated suggestion
                </Button>
              </div>
            )}
          </div>
        )
      })}

      {editing && (
        <RoomKindCrewDialog
          open={Boolean(editing)}
          onOpenChange={(open) => {
            if (!open) setEditing(null)
          }}
          workspaceId={workspaceId}
          moduleId={row.id}
          moduleName={row.name}
          kindName={kindShortName(editing)}
          kindLabel={editing.label}
        />
      )}
    </div>
  )
}
