'use client'

/**
 * PRD-297 Wave 3 (US-302) — crew preview & per-room override controls inside `CreateRoomDialog`.
 */
import { Plus, RotateCcw, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import type { RoomCandidate, RoomKindCrewMember } from '@/lib/rooms/types'

export interface RoomKindCrewSectionProps {
  readonly roomCrew: readonly RoomKindCrewMember[]
  readonly defaultIds: ReadonlySet<number>
  readonly addableAgents: readonly RoomCandidate[]
  readonly crewEdited: boolean
  readonly onRemove: (agentId: number) => void
  readonly onAdd: (candidate: RoomCandidate) => void
  readonly onReset: () => void
}

function CrewMemberRow({
  member,
  isPerRoomAdded,
  onRemove,
}: {
  readonly member: RoomKindCrewMember
  readonly isPerRoomAdded: boolean
  readonly onRemove: (id: number) => void
}) {
  return (
    <li className="flex items-start justify-between gap-2 text-sm">
      <div className="min-w-0">
        <span className="font-medium text-foreground">{member.name}</span>
        {member.is_auto && (
          <span className="ml-1.5 rounded bg-muted px-1.5 py-0.5 text-[11px] text-muted-foreground">Auto</span>
        )}
        {member.purpose && <p className="truncate text-xs text-muted-foreground">{member.purpose}</p>}
        {isPerRoomAdded && (
          <p className="text-[11px] text-amber-600 dark:text-amber-400">
            Added for this room only — if it does not work with this module, it can read but not write its records.
          </p>
        )}
      </div>
      <Button
        type="button"
        size="sm"
        variant="ghost"
        className="h-7 w-7 shrink-0 p-0 text-muted-foreground hover:text-foreground"
        aria-label={`Remove ${member.name}`}
        onClick={() => onRemove(member.id)}
      >
        <X className="h-3.5 w-3.5" aria-hidden="true" />
      </Button>
    </li>
  )
}

function AddableAgentsList({
  addableAgents,
  onAdd,
}: {
  readonly addableAgents: readonly RoomCandidate[]
  readonly onAdd: (candidate: RoomCandidate) => void
}) {
  if (addableAgents.length === 0) return null
  return (
    <div className="space-y-1.5 border-t border-border/60 pt-2">
      <p className="text-xs font-medium text-muted-foreground">Add another agent for this room</p>
      <ul className="max-h-32 space-y-1 overflow-y-auto">
        {addableAgents.map((candidate) => (
          <li key={candidate.id} className="flex items-center justify-between gap-2 text-xs">
            <div className="min-w-0">
              <span className="font-medium text-foreground">{candidate.name}</span>
              {candidate.purpose && <span className="ml-1.5 text-muted-foreground">— {candidate.purpose}</span>}
            </div>
            <Button
              type="button"
              size="sm"
              variant="outline"
              className="h-6 shrink-0 px-2 text-xs"
              aria-label={`Add ${candidate.name}`}
              onClick={() => onAdd(candidate)}
            >
              <Plus className="mr-1 h-3 w-3" aria-hidden="true" />
              Add
            </Button>
          </li>
        ))}
      </ul>
    </div>
  )
}

export function RoomKindCrewSection({
  roomCrew,
  defaultIds,
  addableAgents,
  crewEdited,
  onRemove,
  onAdd,
  onReset,
}: RoomKindCrewSectionProps) {
  return (
    <div className="space-y-2 rounded-lg border border-border p-3" data-testid="room-kind-crew">
      <div className="flex items-center justify-between gap-2">
        <p className="text-sm font-medium text-foreground">
          Crew for this room
          {crewEdited && <span className="ml-1.5 text-xs font-normal text-muted-foreground">(changed for this room only)</span>}
        </p>
        {crewEdited && (
          <Button type="button" size="sm" variant="ghost" className="h-7 px-2 text-xs" onClick={onReset}>
            <RotateCcw className="mr-1 h-3 w-3" aria-hidden="true" />
            Reset crew
          </Button>
        )}
      </div>
      {roomCrew.length === 0 ? (
        <p className="text-xs text-muted-foreground">No agents will join this room.</p>
      ) : (
        <ul className="space-y-1.5">
          {roomCrew.map((member) => (
            <CrewMemberRow
              key={member.id}
              member={member}
              isPerRoomAdded={crewEdited && !member.is_auto && !defaultIds.has(member.id)}
              onRemove={onRemove}
            />
          ))}
        </ul>
      )}
      <AddableAgentsList addableAgents={addableAgents} onAdd={onAdd} />
    </div>
  )
}
