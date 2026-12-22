'use client'

/**
 * PRD-289 Wave 4 (US-402, D12) — muting a room for this person: a mention of them there sends no push to their phone.
 * The answer (`{ muted }`) is written into the room the caller holds (`onChanged`: the open room's cache, which also
 * asks the list again, so its muted mark follows). A refusal shows the backend's sentence.
 */
import { useCallback, useState } from 'react'
import { toast } from 'sonner'
import { muteRoom, unmuteRoom } from '@/lib/rooms/api'
import { roomErrorMessage } from '@/lib/rooms/errors'
import type { Room } from '@/lib/rooms/types'

export const MUTE_FAILED = 'The room could not be muted.'
export const UNMUTE_FAILED = 'The room could not be unmuted.'

export function useRoomMute(room: Room, onChanged: (room: Room) => void) {
  const [saving, setSaving] = useState(false)
  const muted = room.myMuted === true

  const toggle = useCallback(async () => {
    setSaving(true)
    try {
      const answer = await (muted ? unmuteRoom(room.id) : muteRoom(room.id))
      onChanged({ ...room, myMuted: answer.muted === true })
    } catch (failure) {
      toast.error(roomErrorMessage(failure, muted ? UNMUTE_FAILED : MUTE_FAILED))
    } finally {
      setSaving(false)
    }
  }, [muted, room, onChanged])

  return { muted, saving, toggle }
}
