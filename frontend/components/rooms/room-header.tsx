'use client'

/**
 * PRD-289 Wave 1 (US-108) — the open room's header: its name, its kind, who is in it, and what this person may do:
 * see the members (and add, remove or leave), rename and delete (the room's owner or a workspace manager; delete asks
 * first). A refusal shows the backend's sentence. A member also mutes the room for themselves (PRD-289 Wave 4, D12:
 * `MuteToggle`, beside Members).
 */
import { useState } from 'react'
import { ArrowLeft, MoreHorizontal, Pencil, Trash2, Users } from 'lucide-react'
import { toast } from 'sonner'
import { DeleteConfirmation } from '@/components/shared'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { deleteRoom, leaveRoom } from '@/lib/rooms/api'
import { ROOM_KIND_LABELS } from '@/lib/rooms/constants'
import { roomErrorMessage } from '@/lib/rooms/errors'
import type { RoomAbilities } from '@/lib/rooms/permissions'
import type { Room } from '@/lib/rooms/types'
import { MembersDialog } from './members-dialog'
import { MuteToggle } from './mute-toggle'
import { RenameRoomDialog } from './rename-room-dialog'

export const DELETE_FAILED = 'The room could not be deleted.'
export const LEAVE_FAILED = 'You could not leave the room.'

type Open = 'members' | 'rename' | 'delete' | 'leave' | null

export interface RoomHeaderProps {
  readonly room: Room
  readonly abilities: RoomAbilities
  readonly me: number | null
  readonly workspaceId: string | null
  readonly onBack?: () => void
  readonly onChanged: (room: Room) => void
  /** The room is gone for this person: deleted, or left. */
  readonly onGone: () => void
}

/** Run a change; a refusal toasts the backend's sentence and is thrown again so a confirm stays open. */
async function attempt(change: () => Promise<unknown>, fallback: string): Promise<void> {
  try {
    await change()
  } catch (failure) {
    toast.error(roomErrorMessage(failure, fallback))
    throw failure
  }
}

export function RoomHeader({ room, abilities, me, workspaceId, onBack, onChanged, onGone }: RoomHeaderProps) {
  const [open, setOpen] = useState<Open>(null)
  const close = (next: boolean) => {
    if (!next) setOpen(null)
  }

  return (
    <header className="flex items-center gap-2 border-b border-border px-3 py-2">
      {onBack && (
        <Button variant="ghost" size="icon" className="h-8 w-8 md:hidden" aria-label="Back to the rooms" onClick={onBack}>
          <ArrowLeft aria-hidden className="h-4 w-4" />
        </Button>
      )}
      <div className="min-w-0 flex-1">
        <h2 className="truncate text-base font-semibold text-foreground">{room.title}</h2>
        <p className="text-xs text-muted-foreground">{`${room.peopleCount} people · ${room.agentCount} agents`}</p>
      </div>
      <Badge variant="secondary">{ROOM_KIND_LABELS[room.roomKind] ?? room.roomKind}</Badge>
      {room.myRole != null && <MuteToggle room={room} onChanged={onChanged} />}
      <Button variant="ghost" size="sm" onClick={() => setOpen('members')}>
        <Users aria-hidden className="mr-2 h-4 w-4" />
        Members
      </Button>
      {abilities.canManage && (
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button variant="ghost" size="icon" className="h-8 w-8" aria-label="Room actions">
              <MoreHorizontal aria-hidden className="h-4 w-4" />
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end">
            <DropdownMenuItem onSelect={() => setOpen('rename')}>
              <Pencil aria-hidden className="mr-2 h-4 w-4" />
              Rename
            </DropdownMenuItem>
            <DropdownMenuItem className="text-destructive" onSelect={() => setOpen('delete')}>
              <Trash2 aria-hidden className="mr-2 h-4 w-4" />
              Delete
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      )}
      <MembersDialog
        open={open === 'members'}
        onOpenChange={close}
        room={room}
        abilities={abilities}
        me={me}
        workspaceId={workspaceId}
        onChanged={onChanged}
        onLeave={() => setOpen('leave')}
      />
      <RenameRoomDialog open={open === 'rename'} onOpenChange={close} roomId={room.id} title={room.title} onRenamed={onChanged} />
      <DeleteConfirmation
        open={open === 'delete'}
        onOpenChange={close}
        title="Delete this room?"
        description={`This deletes ${room.title} and its messages for everyone in it.`}
        confirmLabel="Delete"
        onConfirm={() => attempt(async () => { await deleteRoom(room.id); onGone() }, DELETE_FAILED)}
      />
      <DeleteConfirmation
        open={open === 'leave'}
        onOpenChange={close}
        title="Leave this room?"
        description="You will no longer see its messages. A member can add you back."
        confirmLabel="Leave"
        destructive={false}
        onConfirm={() => attempt(async () => { await leaveRoom(room.id); onGone() }, LEAVE_FAILED)}
      />
    </header>
  )
}
