'use client'

/**
 * PRD-289 Wave 1 (US-108) — make a room (`POST /api/rooms`): its title, its kind and its first members. Offered only
 * to someone who may make rooms (rooms:create). People are offered only where there is more than one person (D10)
 * and agents only to someone who may run them. A refusal shows the backend's sentence.
 *
 * PRD-290 §5.4 (US-201) & PRD-297 §5.6 (US-302): the kinds are core's (a channel, a stand-up) and those of the modules
 * on in the workspace (`GET /api/rooms/kinds`). Choosing a module's kind shows its effective crew (each agent with what
 * it is for) and lets the person remove an agent or add another eligible workspace agent for this room alone without
 * changing the kind's saved crew.
 */
import { useEffect, useState } from 'react'
import { Plus, RotateCcw, X } from 'lucide-react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { CANDIDATES_FAILED, useRoomCandidates } from '@/hooks/use-room-candidates'
import { useRoomKinds } from '@/hooks/use-room-kinds'
import { createRoom } from '@/lib/rooms/api'
import { ROOM_KINDS, ROOM_TITLE_MAX } from '@/lib/rooms/constants'
import { kindJoinsSentence, kindOptions, leftOutSentence } from '@/lib/rooms/kinds'
import { roomErrorMessage } from '@/lib/rooms/errors'
import { isMe, parseMemberKey } from '@/lib/rooms/members'
import type { NewRoomMember, Room, RoomCandidate, RoomKindCrewMember } from '@/lib/rooms/types'
import { MemberPicker } from './member-picker'

export const CREATE_FAILED = 'The room could not be made.'
const FIRST_KIND = ROOM_KINDS[0]

export interface CreateRoomDialogProps {
  readonly open: boolean
  readonly onOpenChange: (open: boolean) => void
  readonly workspaceId: string | null
  readonly people: boolean
  readonly agents: boolean
  readonly me: number | null
  readonly onCreated: (room: Room) => void
}

function membersOf(keys: readonly string[]): readonly NewRoomMember[] {
  return keys.flatMap((key) => {
    const ref = parseMemberKey(key)
    return ref ? [ref] : []
  })
}

export function CreateRoomDialog({ open, onOpenChange, workspaceId, people, agents, me, onCreated }: CreateRoomDialogProps) {
  const candidates = useRoomCandidates({ workspaceId, people: open && people, agents: open && agents })
  const kinds = kindOptions(useRoomKinds(workspaceId, open).data)
  const [title, setTitle] = useState('')
  const [kind, setKind] = useState<string>(FIRST_KIND)
  const [picked, setPicked] = useState<readonly string[]>([])
  const [roomCrew, setRoomCrew] = useState<readonly RoomKindCrewMember[]>([])
  const [crewEdited, setCrewEdited] = useState(false)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const selectedKind = kinds.find((option) => option.name === kind)
  const hasCrewPreview = Boolean(selectedKind && selectedKind.module !== null && selectedKind.crew !== undefined)

  useEffect(() => {
    if (!open) return
    setTitle('')
    setKind(FIRST_KIND)
    setPicked([])
    setRoomCrew([])
    setCrewEdited(false)
    setError(null)
  }, [open])

  useEffect(() => {
    if (!open) return
    if (selectedKind && selectedKind.module !== null && selectedKind.crew !== undefined) {
      setRoomCrew(selectedKind.crew)
    } else {
      setRoomCrew([])
    }
    setCrewEdited(false)
  }, [open, kind, selectedKind?.crew])

  const joins = kindJoinsSentence(selectedKind)

  const toggle = (key: string, on: boolean) =>
    setPicked((held) => (on ? [...held.filter((k) => k !== key), key] : held.filter((k) => k !== key)))

  const removeCrewMember = (agentId: number) => {
    setRoomCrew((current) => current.filter((member) => member.id !== agentId))
    setCrewEdited(true)
  }

  const addCrewCandidate = (candidate: RoomCandidate) => {
    setRoomCrew((current) => {
      if (current.some((member) => member.id === candidate.id)) return current
      return [
        ...current,
        {
          id: candidate.id,
          name: candidate.name,
          purpose: candidate.purpose ?? null,
          is_auto: false,
        },
      ]
    })
    setCrewEdited(true)
  }

  const resetCrew = () => {
    if (selectedKind?.crew) {
      setRoomCrew(selectedKind.crew)
    }
    setCrewEdited(false)
  }

  const crewIdSet = new Set(roomCrew.map((member) => member.id))
  const addableAgents = hasCrewPreview
    ? candidates.agents.filter((candidate) => !crewIdSet.has(candidate.id))
    : []

  const save = async () => {
    if (!title.trim() || saving) return
    setSaving(true)
    try {
      const members = hasCrewPreview && crewEdited
        ? membersOf(picked).filter((member) => member.type !== 'agent')
        : membersOf(picked)
      const room = await createRoom(
        hasCrewPreview && crewEdited
          ? {
              title: title.trim(),
              roomKind: kind,
              members,
              agentIds: roomCrew.map((member) => member.id),
              includeAuto: false,
            }
          : { title: title.trim(), roomKind: kind, members },
      )
      const notAdded = leftOutSentence(room.leftOut)
      if (notAdded) toast.warning(notAdded)
      onCreated(room)
      onOpenChange(false)
    } catch (failure) {
      setError(roomErrorMessage(failure, CREATE_FAILED))
    } finally {
      setSaving(false)
    }
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Make a room</DialogTitle>
          <DialogDescription>A room holds people and agents together. You are its owner.</DialogDescription>
        </DialogHeader>
        <form className="space-y-4" onSubmit={(event) => { event.preventDefault(); void save() }}>
          <div className="space-y-1">
            <Label htmlFor="room-new-title">Name</Label>
            <Input id="room-new-title" value={title} maxLength={ROOM_TITLE_MAX} onChange={(event) => setTitle(event.target.value)} autoFocus />
          </div>
          <div className="space-y-1">
            <Label htmlFor="room-new-kind">Kind</Label>
            <Select value={kind} onValueChange={setKind}>
              <SelectTrigger id="room-new-kind"><SelectValue /></SelectTrigger>
              <SelectContent>
                {kinds.map((option) => <SelectItem key={option.name} value={option.name}>{option.label}</SelectItem>)}
              </SelectContent>
            </Select>
            {joins && <p className="text-sm text-muted-foreground">{joins}</p>}
          </div>
          {hasCrewPreview && (
            <div className="space-y-2 rounded-lg border border-border p-3" data-testid="room-kind-crew">
              <div className="flex items-center justify-between gap-2">
                <p className="text-sm font-medium text-foreground">
                  Crew for this room
                  {crewEdited && <span className="ml-1.5 text-xs font-normal text-muted-foreground">(changed for this room only)</span>}
                </p>
                {crewEdited && (
                  <Button type="button" size="sm" variant="ghost" className="h-7 px-2 text-xs" onClick={resetCrew}>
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
                    <li key={member.id} className="flex items-start justify-between gap-2 text-sm">
                      <div className="min-w-0">
                        <span className="font-medium text-foreground">{member.name}</span>
                        {member.is_auto && (
                          <span className="ml-1.5 rounded bg-muted px-1.5 py-0.5 text-[11px] text-muted-foreground">Auto</span>
                        )}
                        {member.purpose && (
                          <p className="truncate text-xs text-muted-foreground">{member.purpose}</p>
                        )}
                      </div>
                      <Button
                        type="button"
                        size="sm"
                        variant="ghost"
                        className="h-7 w-7 shrink-0 p-0 text-muted-foreground hover:text-foreground"
                        aria-label={`Remove ${member.name}`}
                        onClick={() => removeCrewMember(member.id)}
                      >
                        <X className="h-3.5 w-3.5" aria-hidden="true" />
                      </Button>
                    </li>
                  ))}
                </ul>
              )}
              {addableAgents.length > 0 && (
                <div className="space-y-1.5 border-t border-border/60 pt-2">
                  <p className="text-xs font-medium text-muted-foreground">Add another agent for this room</p>
                  <ul className="max-h-32 space-y-1 overflow-y-auto">
                    {addableAgents.map((candidate) => (
                      <li key={candidate.id} className="flex items-center justify-between gap-2 text-xs">
                        <div className="min-w-0">
                          <span className="font-medium text-foreground">{candidate.name}</span>
                          {candidate.purpose && (
                            <span className="ml-1.5 text-muted-foreground">— {candidate.purpose}</span>
                          )}
                        </div>
                        <Button
                          type="button"
                          size="sm"
                          variant="outline"
                          className="h-6 shrink-0 px-2 text-xs"
                          aria-label={`Add ${candidate.name}`}
                          onClick={() => addCrewCandidate(candidate)}
                        >
                          <Plus className="mr-1 h-3 w-3" aria-hidden="true" />
                          Add
                        </Button>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}
          {candidates.loading && <p className="text-sm text-muted-foreground">Loading who can join…</p>}
          {Boolean(candidates.error) && <p role="alert" className="text-sm text-destructive">{roomErrorMessage(candidates.error, CANDIDATES_FAILED)}</p>}
          <MemberPicker label="People" rows={candidates.people.filter((row) => !isMe(row, me))} picked={picked} onToggle={toggle} />
          {!hasCrewPreview && (
            <MemberPicker label="Agents" rows={candidates.agents} picked={picked} onToggle={toggle} />
          )}
          {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
          <DialogFooter>
            <Button type="button" variant="outline" onClick={() => onOpenChange(false)}>Cancel</Button>
            <Button type="submit" disabled={!title.trim() || saving}>{saving ? 'Making…' : 'Make the room'}</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
