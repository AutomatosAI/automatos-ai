'use client'

/** A calendar event's menu of actions (split out of calendar-tab.tsx, PRD-251 US-307). */
import type { ReactNode } from 'react'

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import type { EventAction } from './calendar-actions'

export interface EventMenuGroup {
  label: string
  actions: EventAction[]
  note?: string
}

/** `note`, when there is one, is read above the actions: why the event did not run. */
function MenuItems({ actions, note }: { actions: EventAction[]; note?: string }) {
  return (
    <>
      {note && <DropdownMenuLabel className="max-w-[260px] text-xs font-normal text-muted-foreground">{note}</DropdownMenuLabel>}
      {actions.map((a) => (
        <DropdownMenuItem
          key={a.label}
          onSelect={() => a.run()}
          className={a.tone === 'danger' ? 'text-destructive focus:text-destructive' : undefined}
        >
          {a.label}
        </DropdownMenuItem>
      ))}
    </>
  )
}

/** One event's actions, or — for a stacked card — a submenu per member. */
export function EventMenu({
  actions,
  note,
  groups,
  children,
}: {
  actions?: EventAction[]
  note?: string
  groups?: EventMenuGroup[]
  children: ReactNode
}) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>{children}</DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="min-w-[180px]">
        {actions && <MenuItems actions={actions} note={note} />}
        {(groups ?? []).map((g, i) => (
          <DropdownMenuSub key={`${g.label}-${i}`}>
            <DropdownMenuSubTrigger>{g.label}</DropdownMenuSubTrigger>
            <DropdownMenuSubContent>
              <MenuItems actions={g.actions} note={g.note} />
            </DropdownMenuSubContent>
          </DropdownMenuSub>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
