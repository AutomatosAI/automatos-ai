'use client'

/**
 * PRD-289 Wave 1 (US-108), PRD-290 §5.4 (US-201), PRD-297 §5.6 (US-302) — make a room (`POST /api/rooms`).
 */
import { useEffect, useMemo, useState } from 'react'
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
import { roomErrorMessage } from '@/lib/rooms/errors'
import { kindJoinsSentence, kindOptions, leftOutSentence } from '@/lib/rooms/kinds'
import { isMe, parseMemberKey } from '@/lib/rooms/members'
import type { NewRoomMember, Room, RoomCandidate, RoomKindCrewMember, RoomKindOption } from '@/lib/rooms/types'
import { MemberPicker } from './member-picker'
import { RoomKindCrewSection } from './room-kind-crew-section'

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

function buildCreatePayload(
  title: string,
  kind: string,
  picked: readonly string[],
  hasCrewPreview: boolean,
  crewEdited: boolean,
  roomCrew: readonly RoomKindCrewMember[],
) {
  const members = hasCrewPreview
    ? membersOf(picked).filter((member) => member.type !== 'agent')
    : membersOf(picked)
  if (!hasCrewPreview || !crewEdited) {
    return { title: title.trim(), roomKind: kind, members }
  }
  return {
    title: title.trim(),
    roomKind: kind,
    members,
    agentIds: roomCrew.map((member) => member.id),
    includeAuto: false,
  }
}

function useCreateRoomState(open: boolean, kinds: readonly RoomKindOption[]) {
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
    setTitle(''); setKind(FIRST_KIND); setPicked([]); setRoomCrew([]); setCrewEdited(false); setError(null)
  }, [open])

  const changeKind = (nextKind: string) => {
    setKind(nextKind)
    const option = kinds.find((item) => item.name === nextKind)
    const preview = Boolean(option && option.module !== null && option.crew !== undefined)
    setRoomCrew(preview && option?.crew ? option.crew : [])
    setCrewEdited(false)
  }

  useEffect(() => {
    if (!open || crewEdited) return
    setRoomCrew(hasCrewPreview && selectedKind?.crew ? selectedKind.crew : [])
  }, [open, kind, hasCrewPreview, selectedKind?.crew, crewEdited])

  return {
    title, setTitle, kind, setKind: changeKind, picked, setPicked, roomCrew, setRoomCrew,
    crewEdited, setCrewEdited, saving, setSaving, error, setError, selectedKind, hasCrewPreview,
  }
}

export function CreateRoomDialog({ open, onOpenChange, workspaceId, people, agents, me, onCreated }: CreateRoomDialogProps) {
  const candidates = useRoomCandidates({ workspaceId, people: open && people, agents: open && agents })
  const kinds = kindOptions(useRoomKinds(workspaceId, open).data)
  const st = useCreateRoomState(open, kinds)

  const defaultCrewIds = useMemo(() => new Set((st.selectedKind?.crew ?? []).map((m) => m.id)), [st.selectedKind?.crew])
  const crewIdSet = useMemo(() => new Set(st.roomCrew.map((m) => m.id)), [st.roomCrew])
  const addableAgents = st.hasCrewPreview ? candidates.agents.filter((c) => !crewIdSet.has(c.id)) : []
  const joins = kindJoinsSentence(st.selectedKind)

  const toggle = (key: string, on: boolean) =>
    st.setPicked((held) => (on ? [...held.filter((k) => k !== key), key] : held.filter((k) => k !== key)))
  const removeCrew = (id: number) => { st.setRoomCrew((cur) => cur.filter((m) => m.id !== id)); st.setCrewEdited(true) }
  const addCrew = (c: RoomCandidate) => {
    st.setRoomCrew((cur) => cur.some((m) => m.id === c.id) ? cur : [...cur, { id: c.id, name: c.name, purpose: c.purpose ?? null, is_auto: false }])
    st.setCrewEdited(true)
  }
  const resetCrew = () => { if (st.selectedKind?.crew) st.setRoomCrew(st.selectedKind.crew); st.setCrewEdited(false) }

  const save = async () => {
    if (!st.title.trim() || st.saving) return
    st.setSaving(true)
    try {
      const room = await createRoom(buildCreatePayload(st.title, st.kind, st.picked, st.hasCrewPreview, st.crewEdited, st.roomCrew))
      const notAdded = leftOutSentence(room.leftOut)
      if (notAdded) toast.warning(notAdded)
      onCreated(room)
      onOpenChange(false)
    } catch (failure) {
      st.setError(roomErrorMessage(failure, CREATE_FAILED))
    } finally {
      st.setSaving(false)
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
            <Input id="room-new-title" value={st.title} maxLength={ROOM_TITLE_MAX} onChange={(e) => st.setTitle(e.target.value)} autoFocus />
          </div>
          <div className="space-y-1">
            <Label htmlFor="room-new-kind">Kind</Label>
            <Select value={st.kind} onValueChange={st.setKind}>
              <SelectTrigger id="room-new-kind"><SelectValue /></SelectTrigger>
              <SelectContent>
                {kinds.map((option) => <SelectItem key={option.name} value={option.name}>{option.label}</SelectItem>)}
              </SelectContent>
            </Select>
            {joins && <p className="text-sm text-muted-foreground">{joins}</p>}
          </div>
          {st.hasCrewPreview && (
            <RoomKindCrewSection roomCrew={st.roomCrew} defaultIds={defaultCrewIds} addableAgents={addableAgents} crewEdited={st.crewEdited} onRemove={removeCrew} onAdd={addCrew} onReset={resetCrew} />
          )}
          {candidates.loading && <p className="text-sm text-muted-foreground">Loading who can join…</p>}
          {Boolean(candidates.error) && <p role="alert" className="text-sm text-destructive">{roomErrorMessage(candidates.error, CANDIDATES_FAILED)}</p>}
          <MemberPicker label="People" rows={candidates.people.filter((row) => !isMe(row, me))} picked={st.picked} onToggle={toggle} />
          {!st.hasCrewPreview && <MemberPicker label="Agents" rows={candidates.agents} picked={st.picked} onToggle={toggle} />}
          {st.error && <p role="alert" className="text-sm text-destructive">{st.error}</p>}
          <DialogFooter>
            <Button type="button" variant="outline" onClick={() => onOpenChange(false)}>Cancel</Button>
            <Button type="submit" disabled={!st.title.trim() || st.saving}>{st.saving ? 'Making…' : 'Make the room'}</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
