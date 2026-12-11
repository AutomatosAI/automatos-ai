'use client'

/**
 * PRD-300 §5.14 (US-210) — a tile's menu: "How this is made" for everyone, "Change" and "Remove" for a manager, and
 * no other item, ever. An item is there only when the page gave its handler; with none, there is no menu button.
 * The app's own dropdown: a keyboard opens it with Enter or Space, and Escape closes it.
 */
import { MoreHorizontal, Pencil, Tag, Trash2 } from 'lucide-react'

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { CHANGE, HOW_THIS_IS_MADE, REMOVE, tileMenu } from '@/lib/dashboards/labels'

import { useTileContext, type TileContextValue } from './tile-context'

interface MenuItems {
  readonly howMade?: () => void
  readonly change?: () => void
  readonly remove?: () => void
}

/** The items a tile's menu holds for this page and viewer: each only with its handler, Change and Remove only for a manager. */
export function menuItemsOf(tile: TileContextValue, componentId: string): MenuItems {
  const { onHowMade, onChangeTile, onRemoveTile, canManage } = tile
  return {
    howMade: onHowMade === undefined ? undefined : () => onHowMade(componentId),
    change: canManage && onChangeTile !== undefined ? () => onChangeTile(componentId) : undefined,
    remove: canManage && onRemoveTile !== undefined ? () => onRemoveTile(componentId) : undefined,
  }
}

const ITEM = 'gap-2 text-[13px]'

export function TileMenu({ componentId, label }: { componentId: string; label: string }) {
  const items = menuItemsOf(useTileContext(), componentId)
  if (items.howMade === undefined && items.change === undefined && items.remove === undefined) return null
  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        aria-label={tileMenu(label)}
        className="inline-flex h-6 w-6 flex-none items-center justify-center rounded-[5px] border border-transparent text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring data-[state=open]:border-border data-[state=open]:bg-secondary data-[state=open]:text-foreground"
      >
        <MoreHorizontal aria-hidden className="h-3.5 w-3.5" />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-[200px]">
        {items.howMade && (
          <DropdownMenuItem className={ITEM} onSelect={items.howMade}>
            <Tag aria-hidden className="h-3.5 w-3.5" />
            {HOW_THIS_IS_MADE}
          </DropdownMenuItem>
        )}
        {items.change && (
          <DropdownMenuItem className={ITEM} onSelect={items.change}>
            <Pencil aria-hidden className="h-3.5 w-3.5" />
            {CHANGE}
          </DropdownMenuItem>
        )}
        {items.remove && items.howMade && <DropdownMenuSeparator />}
        {items.remove && (
          <DropdownMenuItem className={`${ITEM} text-destructive`} onSelect={items.remove}>
            <Trash2 aria-hidden className="h-3.5 w-3.5" />
            {REMOVE}
          </DropdownMenuItem>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
