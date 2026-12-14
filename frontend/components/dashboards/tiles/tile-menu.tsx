'use client'

/**
 * PRD-300 §5.14 (US-210) — a tile's menu: "How this is made" for everyone; for a manager, "Ask Auto about this tile"
 * (the "Tell Auto" bar attaches the tile: it replaced "Change", whose work the frame's controls do once "Change this
 * dashboard" is on) and "Remove". An item is there only when the page gave its handler; with none, there is no menu
 * button. The app's own dropdown: a keyboard opens it with Enter or Space, and Escape closes it.
 *
 * More chart kinds (14 Dec 2026, ruling 4): a chart with figures also offers "Show the figures" (and, once shown, "Show
 * the chart") to anyone, first in the menu: it needs no handler from the page (./tile-figures.tsx).
 */
import { BarChart3, MessageSquarePlus, MoreHorizontal, Table2, Tag, Trash2 } from 'lucide-react'

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { HOW_THIS_IS_MADE, REMOVE, tileMenu } from '@/lib/dashboards/labels'
import { SHOW_CHART, SHOW_FIGURES } from '@/lib/dashboards/labels-chart-view'
import { ASK_AUTO_ABOUT_TILE } from '@/lib/dashboards/labels-tell-auto'

import { useTileContext, type TileContextValue } from './tile-context'
import type { FiguresItem } from './tile-figures'

interface MenuItems {
  readonly howMade?: () => void
  readonly askAuto?: () => void
  readonly remove?: () => void
}

/** The items a tile's menu holds for this page and viewer: each only with its handler, all but How this is made only for a manager. */
export function menuItemsOf(tile: TileContextValue, componentId: string): MenuItems {
  const { onHowMade, onAskAuto, onRemoveTile, canManage } = tile
  return {
    howMade: onHowMade === undefined ? undefined : () => onHowMade(componentId),
    askAuto: canManage && onAskAuto !== undefined ? () => onAskAuto(componentId) : undefined,
    remove: canManage && onRemoveTile !== undefined ? () => onRemoveTile(componentId) : undefined,
  }
}

const ITEM = 'gap-2 text-[13px]'

function FiguresMenuItem({ figures }: { figures: FiguresItem }) {
  const Icon = figures.asTable ? BarChart3 : Table2
  return (
    <DropdownMenuItem className={ITEM} onSelect={figures.toggle}>
      <Icon aria-hidden className="h-3.5 w-3.5" />
      {figures.asTable ? SHOW_CHART : SHOW_FIGURES}
    </DropdownMenuItem>
  )
}

export interface TileMenuProps {
  readonly componentId: string
  readonly label: string
  /** A chart's "Show the figures", while it has figures to show. */
  readonly figures?: FiguresItem
}

export function TileMenu({ componentId, label, figures }: TileMenuProps) {
  const items = menuItemsOf(useTileContext(), componentId)
  const pageItems = Object.values(items).some((item) => item !== undefined)
  if (!pageItems && figures === undefined) return null
  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        aria-label={tileMenu(label)}
        className="inline-flex h-6 w-6 flex-none items-center justify-center rounded-[5px] border border-transparent text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring data-[state=open]:border-border data-[state=open]:bg-secondary data-[state=open]:text-foreground"
      >
        <MoreHorizontal aria-hidden className="h-3.5 w-3.5" />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-[200px]">
        {figures && <FiguresMenuItem figures={figures} />}
        {figures && pageItems && <DropdownMenuSeparator />}
        {items.howMade && (
          <DropdownMenuItem className={ITEM} onSelect={items.howMade}>
            <Tag aria-hidden className="h-3.5 w-3.5" />
            {HOW_THIS_IS_MADE}
          </DropdownMenuItem>
        )}
        {items.askAuto && (
          <DropdownMenuItem className={ITEM} onSelect={items.askAuto}>
            <MessageSquarePlus aria-hidden className="h-3.5 w-3.5" />
            {ASK_AUTO_ABOUT_TILE}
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
