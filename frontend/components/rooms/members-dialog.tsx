'use client'

/**
 * PRD-289 Wave 1 (US-108) — a room's members, each with their room role. The room's owner (or a workspace manager)
 * may add and remove members; a member may leave. Each change answers the room as it now is; a refusal shows the
 * backend's sentence. Removing one asks first (PRD-315 8.5).
 */
import { useState } from 'react'
import { Bot, LogOut, User, UserMinus } from 'lucide-react'
import { toast } from 'sonner'
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { removeRoomMember } from '@/lib/rooms/api'
import { ROOM_ROLE_LABELS } from '@/lib/rooms/constants'
import { roomErrorMessage } from '@/lib/rooms/errors'
import { isMe, memberKey } from '@/lib/rooms/members'
import type { RoomAbilities } from '@/lib/rooms/permissions'
import type { Room, RoomMember } from '@/lib/rooms/types'
import { AddMemberForm } from './add-member-form'

export const REMOVE_FAILED = 'The member could not be removed.'

/** What a removed person, or agent, loses; either can be added again. */
const LOSES: Record<RoomMember['type'], string> = {
  user: 'They no longer see its messages. You can add them again.',
  agent: 'It no longer takes part in the room. You can add it again.',
}

export interface MembersDialogProps {
  readonly open: boolean
  readonly onOpenChange: (open: boolean) => void
  readonly room: Room
  readonly abilities: RoomAbilities
  readonly me: number | null
  readonly workspaceId: string | null
  readonly onChanged: (room: Room) => void
  readonly onLeave: () => void
}

interface MemberRowProps {
  readonly member: RoomMember
  readonly mine: boolean
  readonly removable: boolean
  readonly busy: boolean
  readonly onRemove: () => void
}

function MemberRow({ member, mine, removable, busy, onRemove }: MemberRowProps) {
  const Icon = member.type === 'agent' ? Bot : User
  return (
    <li className="flex items-center gap-3 py-2">
      <Icon aria-hidden className={member.type === 'agent' ? 'h-4 w-4 text-agent' : 'h-4 w-4 text-muted-foreground'} />
      <span className="min-w-0 flex-1 truncate text-sm">{mine ? `${member.name} (you)` : member.name}</span>
      <span className="text-xs text-muted-foreground">
        {member.type === 'agent' ? 'Agent' : ROOM_ROLE_LABELS[member.role] ?? member.role}
      </span>
      {removable && (
        <Button variant="ghost" size="icon" className="h-8 w-8" aria-label={`Remove ${member.name}`} disabled={busy} onClick={onRemove}>
          <UserMinus aria-hidden className="h-4 w-4" />
        </Button>
      )}
    </li>
  )
}

export function MembersDialog({ open, onOpenChange, room, abilities, me, workspaceId, onChanged, onLeave }: MembersDialogProps) {
  const [busy, setBusy] = useState<string | null>(null)
  const [asked, setAsked] = useState<RoomMember | null>(null)
  const canAdd = abilities.canAddPeople || abilities.canAddAgents

  const remove = async (member: RoomMember) => {
    setBusy(memberKey(member))
    try {
      onChanged(await removeRoomMember(room.id, member.type, member.id))
    } catch (failure) {
      toast.error(roomErrorMessage(failure, REMOVE_FAILED))
      throw failure  // the question stays open, so the owner can try again
    } finally {
      setBusy(null)
    }
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Members</DialogTitle>
          <DialogDescription>
            {`${room.peopleCount === 1 ? '1 person' : `${room.peopleCount} people`} and ${room.agentCount === 1 ? '1 agent' : `${room.agentCount} agents`} in ${room.title}.`}
          </DialogDescription>
        </DialogHeader>
        <ul className="max-h-72 divide-y divide-border overflow-y-auto" aria-label="Room members">
          {room.members.map((member) => (
            <MemberRow
              key={memberKey(member)}
              member={member}
              mine={isMe(member, me)}
              removable={abilities.canManage && !isMe(member, me)}
              busy={busy === memberKey(member)}
              onRemove={() => setAsked(member)}
            />
          ))}
        </ul>
        {canAdd && (
          <AddMemberForm
            room={room}
            workspaceId={workspaceId}
            people={abilities.canAddPeople}
            agents={abilities.canAddAgents}
            onChanged={onChanged}
          />
        )}
        {abilities.canLeave && (
          <div className="flex justify-end border-t border-border pt-3">
            <Button variant="outline" onClick={onLeave}>
              <LogOut aria-hidden className="mr-2 h-4 w-4" />
              Leave the room
            </Button>
          </div>
        )}
      </DialogContent>
      {asked && (
        <DeleteConfirmation
          open
          onOpenChange={(next) => !next && setAsked(null)}
          title={`Remove ${asked.name} from ${room.title}?`}
          description={LOSES[asked.type]}
          confirmLabel="Remove"
          onConfirm={() => remove(asked)}
        />
      )}
    </Dialog>
  )
}
