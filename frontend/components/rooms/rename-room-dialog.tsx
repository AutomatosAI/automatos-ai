'use client'

/**
 * PRD-289 Wave 1 (US-108) — rename a room (`PATCH /api/rooms/{id}`), offered to its owner and to a workspace manager.
 * A refusal keeps the dialog open with the backend's sentence.
 */
import { useEffect, useState } from 'react'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { renameRoom } from '@/lib/rooms/api'
import { ROOM_TITLE_MAX } from '@/lib/rooms/constants'
import { roomErrorMessage } from '@/lib/rooms/errors'
import type { Room } from '@/lib/rooms/types'

export const RENAME_FAILED = 'The room could not be renamed.'

export interface RenameRoomDialogProps {
  readonly open: boolean
  readonly onOpenChange: (open: boolean) => void
  readonly roomId: string
  readonly title: string
  readonly onRenamed: (room: Room) => void
}

export function RenameRoomDialog({ open, onOpenChange, roomId, title, onRenamed }: RenameRoomDialogProps) {
  const [value, setValue] = useState(title)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (open) {
      setValue(title)
      setError(null)
    }
  }, [open, title])

  const save = async () => {
    const next = value.trim()
    if (!next || saving) return
    setSaving(true)
    try {
      onRenamed(await renameRoom(roomId, next))
      onOpenChange(false)
    } catch (failure) {
      setError(roomErrorMessage(failure, RENAME_FAILED))
    } finally {
      setSaving(false)
    }
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent size="sm">
        <DialogHeader>
          <DialogTitle>Rename the room</DialogTitle>
          <DialogDescription>Everyone in the room sees the new name.</DialogDescription>
        </DialogHeader>
        <form
          className="space-y-2"
          onSubmit={(event) => {
            event.preventDefault()
            void save()
          }}
        >
          <Label htmlFor="room-rename-title">Name</Label>
          <Input
            id="room-rename-title"
            value={value}
            maxLength={ROOM_TITLE_MAX}
            onChange={(event) => setValue(event.target.value)}
            autoFocus
          />
          {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
          <DialogFooter>
            <Button type="button" variant="outline" onClick={() => onOpenChange(false)}>Cancel</Button>
            <Button type="submit" disabled={!value.trim() || saving}>{saving ? 'Saving…' : 'Rename'}</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
