'use client'

/**
 * PRD-289 Wave 1 (US-108) — the first members of a new room, ticked from the workspace's people and agents
 * (hooks/use-room-candidates.ts). Each list shows only when it is offered; the person making the room is its owner and
 * is not listed.
 */
import { Checkbox } from '@/components/ui/checkbox'
import { memberKey } from '@/lib/rooms/members'
import type { RoomCandidate } from '@/lib/rooms/types'

export interface MemberPickerProps {
  readonly label: string
  readonly rows: readonly RoomCandidate[]
  readonly picked: readonly string[]
  readonly onToggle: (key: string, on: boolean) => void
}

export function MemberPicker({ label, rows, picked, onToggle }: MemberPickerProps) {
  if (rows.length === 0) return null
  return (
    <fieldset className="space-y-1">
      <legend className="text-sm font-medium text-foreground">{label}</legend>
      <ul className="max-h-40 space-y-1 overflow-y-auto rounded-lg border border-border p-2">
        {rows.map((row) => {
          const key = memberKey(row)
          const id = `room-pick-${key.replace(':', '-')}`
          return (
            <li key={key} className="flex items-center gap-2">
              <Checkbox id={id} checked={picked.includes(key)} onCheckedChange={(on) => onToggle(key, on === true)} />
              <label htmlFor={id} className="min-w-0 flex-1 cursor-pointer truncate text-sm">{row.name}</label>
            </li>
          )
        })}
      </ul>
    </fieldset>
  )
}
