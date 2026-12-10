'use client'

/**
 * PRD-297 Wave 5 (US-501, §5.8, D8) — open a room from a board ticket (`POST /api/v1/tasks/{task_id}/room`).
 *
 * The person chooses the room kind (any offered module kind in the workspace, or a plain Channel / Stand-up),
 * previews the crew when a module kind is selected, and submits. Core makes the room as this person, adds the
 * kind's crew, posts the ticket's title and description as their first message quoted as data, and links both sides.
 */
import { useEffect, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { useRouter } from 'next/navigation'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { boardQueryKeys } from '@/hooks/use-board-tasks'
import { useRoomKinds } from '@/hooks/use-room-kinds'
import { roomsQueryKeys } from '@/hooks/use-rooms'
import { openRoomFromTicket } from '@/lib/rooms/api'
import { ROOM_KINDS } from '@/lib/rooms/constants'
import { roomErrorMessage } from '@/lib/rooms/errors'
import { kindJoinsSentence, kindOptions, leftOutSentence } from '@/lib/rooms/kinds'
import { roomHref } from '@/lib/rooms/links'
import type { OpenedTicketRoom } from '@/lib/rooms/types'
import type { BoardTask } from '@/types/board'

export const OPEN_ROOM_FAILED = 'The room could not be opened.'
const FIRST_KIND = ROOM_KINDS[0]

export interface OpenTicketRoomDialogProps {
  readonly task: BoardTask
  readonly open: boolean
  readonly onOpenChange: (open: boolean) => void
  readonly workspaceId: string | null
  readonly onOpened?: (room: OpenedTicketRoom) => void
}

export function OpenTicketRoomDialog({ task, open, onOpenChange, workspaceId, onOpened }: OpenTicketRoomDialogProps) {
  const router = useRouter()
  const queryClient = useQueryClient()
  const kinds = kindOptions(useRoomKinds(workspaceId, open).data)
  const [kind, setKind] = useState<string>(FIRST_KIND)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const selectedKind = kinds.find((option) => option.name === kind)
  const joins = kindJoinsSentence(selectedKind)
  const crew = selectedKind && selectedKind.module !== null ? selectedKind.crew : undefined

  useEffect(() => {
    if (!open) return
    setKind(FIRST_KIND)
    setError(null)
  }, [open])

  const submit = async () => {
    if (saving) return
    setSaving(true)
    setError(null)
    try {
      const room = await openRoomFromTicket(task.id, { roomKind: kind })
      const notAdded = leftOutSentence(room.leftOut)
      if (notAdded) toast.warning(notAdded)
      if (room.alreadyLinked) toast.info('Opened the room already linked to this ticket.')
      queryClient.setQueryData(roomsQueryKeys.room(room.id), room)
      void queryClient.invalidateQueries({ queryKey: roomsQueryKeys.list })
      void queryClient.invalidateQueries({ queryKey: boardQueryKeys.all })
      onOpened?.(room)
      onOpenChange(false)
      router.push(roomHref(room.id) as any)
    } catch (failure) {
      setError(roomErrorMessage(failure, OPEN_ROOM_FAILED))
    } finally {
      setSaving(false)
    }
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Open a room</DialogTitle>
          <DialogDescription>
            Choose a room kind for {task.number ? `${task.number} ` : ''}{task.name}. Its title and description will be posted as your first message, quoted as data.
          </DialogDescription>
        </DialogHeader>
        <form className="space-y-4" onSubmit={(event) => { event.preventDefault(); void submit() }}>
          <div className="space-y-1">
            <Label htmlFor="ticket-room-kind">Kind</Label>
            <Select value={kind} onValueChange={setKind}>
              <SelectTrigger id="ticket-room-kind"><SelectValue /></SelectTrigger>
              <SelectContent>
                {kinds.map((option) => (
                  <SelectItem key={option.name} value={option.name}>{option.label}</SelectItem>
                ))}
              </SelectContent>
            </Select>
            {joins && <p className="text-sm text-muted-foreground">{joins}</p>}
          </div>

          {crew !== undefined && (
            <div className="space-y-2 rounded-lg border border-border p-3" data-testid="ticket-room-crew">
              <p className="text-sm font-medium text-foreground">Crew for this room</p>
              {crew.length === 0 ? (
                <p className="text-xs text-muted-foreground">No agents will join this room.</p>
              ) : (
                <ul className="space-y-1.5">
                  {crew.map((member) => (
                    <li key={member.id} className="text-sm">
                      <span className="font-medium text-foreground">{member.name}</span>
                      {member.is_auto && (
                        <span className="ml-1.5 rounded bg-muted px-1.5 py-0.5 text-[11px] text-muted-foreground">Auto</span>
                      )}
                      {member.purpose && (
                        <p className="truncate text-xs text-muted-foreground">{member.purpose}</p>
                      )}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}

          {error && <p role="alert" className="text-sm text-destructive">{error}</p>}

          <DialogFooter>
            <Button type="button" variant="outline" onClick={() => onOpenChange(false)}>Cancel</Button>
            <Button type="submit" disabled={saving}>{saving ? 'Opening…' : 'Open the room'}</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
