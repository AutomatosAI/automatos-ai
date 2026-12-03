'use client'

/**
 * PRD-289 Wave 4 (US-402, D12) — the open room's mute switch, beside its Members button, for a member only. Muted, a
 * mention of this person in the room sends no push to their phone; the room still shows every message.
 */
import { Bell, BellOff } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { useRoomMute } from '@/hooks/use-room-mute'
import type { Room } from '@/lib/rooms/types'

export const MUTE_LABEL = 'Mute this room'
export const MUTED_HINT = 'Muted: a mention here sends no push to your phone'
export const UNMUTED_HINT = 'Mute: a mention here sends no push to your phone'

export interface MuteToggleProps {
  readonly room: Room
  readonly onChanged: (room: Room) => void
}

export function MuteToggle({ room, onChanged }: MuteToggleProps) {
  const { muted, saving, toggle } = useRoomMute(room, onChanged)
  const Icon = muted ? BellOff : Bell
  return (
    <Button
      variant="ghost"
      size="icon"
      className="h-8 w-8"
      aria-label={MUTE_LABEL}
      aria-pressed={muted}
      title={muted ? MUTED_HINT : UNMUTED_HINT}
      disabled={saving}
      onClick={() => void toggle()}
    >
      <Icon aria-hidden className="h-4 w-4" />
    </Button>
  )
}
