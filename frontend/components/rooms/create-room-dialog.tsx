'use client'

/**
 * PRD-289 Wave 1 (US-108) — make a room (`POST /api/rooms`): its title, its kind and its first members. Offered only
 * to someone who may make rooms (rooms:create). People are offered only where there is more than one person (D10)
 * and agents only to someone who may run them. A refusal shows the backend's sentence.
 *
 * PRD-290 §5.4 (US-201): the kinds are core's (a channel, a stand-up) and those of the modules on in the workspace
 * (`GET /api/rooms/kinds`). A module's kind adds its agents, and Auto when it says so; the server names any it left
 * out, and the person is told.
 */
import { useEffect, useState } from 'react'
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
import type { NewRoomMember, Room } from '@/lib/rooms/types'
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
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!open) return
    setTitle('')
    setKind(FIRST_KIND)
    setPicked([])
    setError(null)
  }, [open])

  const joins = kindJoinsSentence(kinds.find((option) => option.name === kind))

  const toggle = (key: string, on: boolean) =>
    setPicked((held) => (on ? [...held.filter((k) => k !== key), key] : held.filter((k) => k !== key)))

  const save = async () => {
    if (!title.trim() || saving) return
    setSaving(true)
    try {
      const room = await createRoom({ title: title.trim(), roomKind: kind, members: membersOf(picked) })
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
          {candidates.loading && <p className="text-sm text-muted-foreground">Loading who can join…</p>}
          {candidates.error && <p role="alert" className="text-sm text-destructive">{roomErrorMessage(candidates.error, CANDIDATES_FAILED)}</p>}
          <MemberPicker label="People" rows={candidates.people.filter((row) => !isMe(row, me))} picked={picked} onToggle={toggle} />
          <MemberPicker label="Agents" rows={candidates.agents} picked={picked} onToggle={toggle} />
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
