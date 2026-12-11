'use client'

/**
 * PRD-300 (US-212) — the bar's More menu, a manager's: "Who can see it", then "Delete this dashboard". The app's own
 * dropdown, not modal, so the dialog an item opens takes the focus cleanly once the menu closes.
 */
import { MoreHorizontal, Trash2, Users } from 'lucide-react'

import { Button } from '@/components/ui/button'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { DELETE_THIS_DASHBOARD, MORE_FOR_DASHBOARD, WHO_CAN_SEE } from '@/lib/dashboards/labels'

import { BAR_BUTTON, BAR_ICON } from './bar-button'

const ITEM = 'gap-2 text-[13px]'

export function MoreMenu({ onWhoCanSee, onDelete }: { onWhoCanSee: () => void; onDelete: () => void }) {
  return (
    <DropdownMenu modal={false}>
      <DropdownMenuTrigger asChild>
        <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} aria-label={MORE_FOR_DASHBOARD}>
          <MoreHorizontal aria-hidden className={BAR_ICON} />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-[230px]">
        <DropdownMenuItem className={ITEM} onSelect={onWhoCanSee}>
          <Users aria-hidden className={BAR_ICON} />
          {WHO_CAN_SEE}
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuItem className={`${ITEM} text-destructive`} onSelect={onDelete}>
          <Trash2 aria-hidden className={BAR_ICON} />
          {DELETE_THIS_DASHBOARD}
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
