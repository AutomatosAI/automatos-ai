'use client'

/**
 * PRD-289 Wave 1 (US-108, D10) — add a member to a room: a person in a room role, or an agent (always a member). People
 * are offered only where there is more than one person (never on the local edition) and agents only to someone who may
 * run them; both only to the room's owner or a workspace manager (lib/rooms/permissions.ts). The backend refuses anyone
 * who may not join, and its sentence is shown.
 */
import { useState } from 'react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectGroup, SelectItem, SelectLabel, SelectTrigger, SelectValue } from '@/components/ui/select'
import { CANDIDATES_FAILED, useRoomCandidates } from '@/hooks/use-room-candidates'
import { addRoomMember } from '@/lib/rooms/api'
import { ROOM_ROLE_LABELS, ROOM_ROLES } from '@/lib/rooms/constants'
import { roomErrorMessage } from '@/lib/rooms/errors'
import { memberKey, notInRoom, parseMemberKey } from '@/lib/rooms/members'
import type { Room, RoomCandidate } from '@/lib/rooms/types'

export const ADD_FAILED = 'The member could not be added.'
export const NO_CANDIDATES = 'Everyone who can join is already here.'
const DEFAULT_ROLE = 'member'

export interface AddMemberFormProps {
  readonly room: Room
  readonly workspaceId: string | null
  readonly people: boolean
  readonly agents: boolean
  readonly onChanged: (room: Room) => void
}

function CandidateGroup({ label, rows }: { label: string; rows: readonly RoomCandidate[] }) {
  if (rows.length === 0) return null
  return (
    <SelectGroup>
      <SelectLabel>{label}</SelectLabel>
      {rows.map((row) => (
        <SelectItem key={memberKey(row)} value={memberKey(row)}>{row.name}</SelectItem>
      ))}
    </SelectGroup>
  )
}

export function AddMemberForm({ room, workspaceId, people, agents, onChanged }: AddMemberFormProps) {
  const candidates = useRoomCandidates({ workspaceId, people, agents })
  const [picked, setPicked] = useState('')
  const [role, setRole] = useState(DEFAULT_ROLE)
  const [adding, setAdding] = useState(false)
  const freePeople = notInRoom(candidates.people, room.members)
  const freeAgents = notInRoom(candidates.agents, room.members)
  const chosen = parseMemberKey(picked)

  const add = async () => {
    if (!chosen || adding) return
    setAdding(true)
    try {
      const member = chosen.type === 'user' ? { ...chosen, role } : chosen
      onChanged(await addRoomMember(room.id, member))
      setPicked('')
      setRole(DEFAULT_ROLE)
    } catch (failure) {
      toast.error(roomErrorMessage(failure, ADD_FAILED))
    } finally {
      setAdding(false)
    }
  }

  if (candidates.error) return <p role="alert" className="text-sm text-destructive">{roomErrorMessage(candidates.error, CANDIDATES_FAILED)}</p>
  if (!candidates.loading && freePeople.length + freeAgents.length === 0) {
    return <p className="text-sm text-muted-foreground">{NO_CANDIDATES}</p>
  }
  return (
    <div className="flex flex-wrap items-end gap-2">
      <div className="min-w-[12rem] flex-1 space-y-1">
        <Label htmlFor="room-add-member">Add someone</Label>
        <Select value={picked} onValueChange={setPicked} disabled={candidates.loading}>
          <SelectTrigger id="room-add-member">
            <SelectValue placeholder={candidates.loading ? 'Loading…' : 'Choose a person or an agent'} />
          </SelectTrigger>
          <SelectContent>
            <CandidateGroup label="People" rows={freePeople} />
            <CandidateGroup label="Agents" rows={freeAgents} />
          </SelectContent>
        </Select>
      </div>
      {chosen?.type === 'user' && (
        <div className="w-32 space-y-1">
          <Label htmlFor="room-add-role">Room role</Label>
          <Select value={role} onValueChange={setRole}>
            <SelectTrigger id="room-add-role"><SelectValue /></SelectTrigger>
            <SelectContent>
              {ROOM_ROLES.map((name) => (
                <SelectItem key={name} value={name}>{ROOM_ROLE_LABELS[name]}</SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      )}
      <Button onClick={() => void add()} disabled={!chosen || adding}>{adding ? 'Adding…' : 'Add'}</Button>
    </div>
  )
}
