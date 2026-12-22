'use client'

/**
 * PRD-291 §4.10 — an icon-only rail's entry with sub-entries: Studio's rail (60 wide) and, beyond
 * what the PRD names, the classic rail folded to icons (64 wide), where the pages' own tab rows are
 * gone and the sub-pages would otherwise be out of reach.
 *
 * The icon carries a small corner mark. Pressing it, Enter, Space or the Right arrow opens a small
 * menu of its sub-entries beside the rail; Esc or the Left arrow closes it and focus returns to the
 * icon; a click outside closes it; choosing a sub-entry goes there and closes it. The sub-entry
 * that is the page is marked in it.
 *
 * Built on the app's dropdown menu (components/ui/dropdown-menu.tsx, Radix): it already gives the
 * trigger `aria-haspopup`/`aria-expanded`, opens on a press, Enter and Space, moves focus into the
 * menu and between its items with the arrows, closes on Esc and on a click outside, and returns
 * focus to the trigger. Only the Right and Left arrows are added here. It is not modal, so a click
 * on another rail icon both closes it and does what it does.
 *
 * PRD-292 §4.4: Command Centre's Summary, Questions and Watchlist carry a count in it. The menu's
 * content (components/ui/dropdown-menu.tsx, no `forceMount`) is mounted only while it is open, so
 * the counts are read only then (sub-entry-counts.tsx).
 */
import Link from 'next/link'
import { useState, type KeyboardEvent, type ReactNode } from 'react'

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { cn } from '@/lib/utils'
import { railEntryName, subEntryLinkName } from './copy'
import { countFor, type SubEntryCounts } from './counts'
import type { NavEntryView } from './model'
import { SubEntryCountsScope, SubEntryText } from './sub-entry-counts'

/** The gap between the rail and its menu, in pixels. */
const RAIL_MENU_GAP = 8
const OPEN_KEY = 'ArrowRight'
const CLOSE_KEY = 'ArrowLeft'

/** Finds the corner mark (it carries `data-sub-entries-mark`). */
export const SUB_ENTRIES_MARK_SELECTOR = '[data-sub-entries-mark]'

const MARK_CLASS =
  'pointer-events-none absolute bottom-[3px] right-[3px] h-0 w-0 border-b-4 border-l-4 border-b-current border-l-transparent'
const ITEM_CLASS = 'w-full cursor-pointer'
const ITEM_PAGE_CLASS = 'bg-secondary font-medium text-foreground'
const ITEM_REST_CLASS = 'text-muted-foreground'
/** PRD-292 §4.4: a sub-entry's count, a small muted pill after its label on the menu's own tokens. */
const COUNT_CLASS = 'ml-auto shrink-0 rounded-full bg-secondary px-1.5 text-xs font-semibold tabular-nums text-muted-foreground'

interface RailSubMenuProps {
  readonly view: NavEntryView
  /** The trigger's classes: the rail's own look for an icon (Studio's `.sh-item`, or the classic row). */
  readonly triggerClassName: string
  /** The icon as the rail draws it. */
  readonly icon: ReactNode
  /**
   * Anything else the rail draws in an icon (the classic rail's hover label). It sits inside the trigger button, so
   * it is phrasing content (a `span`, never a `div`), and it is left out while the menu is open, so a hover label is
   * never drawn beside the open menu.
   */
  readonly extra?: ReactNode
}

/** The small corner mark on an icon whose entry has sub-entries. */
function SubEntriesMark() {
  return <span aria-hidden data-sub-entries-mark="" className={MARK_CLASS} />
}

/** The menu's items: each sub-entry as a link, with its count when it has one. */
function RailSubMenuItems({ view, counts }: { view: NavEntryView; counts: SubEntryCounts }) {
  return (
    <>
      {view.subEntries.map(({ child, isPage }) => {
        const count = countFor(counts, child.id)
        return (
          <DropdownMenuItem key={child.id} asChild className={cn(ITEM_CLASS, isPage ? ITEM_PAGE_CLASS : ITEM_REST_CLASS)}>
            <Link
              href={child.href}
              aria-current={isPage ? 'page' : undefined}
              aria-label={subEntryLinkName(child.label, child.id, count)}
            >
              <SubEntryText child={child} count={count} countClassName={COUNT_CLASS} />
            </Link>
          </DropdownMenuItem>
        )
      })}
    </>
  )
}

export function RailSubMenu({ view, triggerClassName, icon, extra }: RailSubMenuProps) {
  const [open, setOpen] = useState(false)
  const { label } = view.entry
  const name = railEntryName(label, view.holdsPage)

  const openOnRight = (event: KeyboardEvent<HTMLButtonElement>) => {
    if (event.key !== OPEN_KEY) return
    event.preventDefault()
    setOpen(true)
  }
  const closeOnLeft = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key !== CLOSE_KEY) return
    event.preventDefault()
    setOpen(false)
  }

  return (
    <DropdownMenu open={open} onOpenChange={setOpen} modal={false}>
      <DropdownMenuTrigger asChild onKeyDown={openOnRight}>
        <button type="button" className={cn('relative', triggerClassName)} aria-label={name} title={label}>
          {icon}
          <SubEntriesMark />
          {!open && extra}
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent side="right" align="start" sideOffset={RAIL_MENU_GAP} className="min-w-[200px]" onKeyDown={closeOnLeft}>
        <DropdownMenuLabel>{label}</DropdownMenuLabel>
        {/* The content is mounted only while the menu is open (and while it fades out), so its items are shown. */}
        <SubEntryCountsScope
          entryId={view.entry.id}
          shown
          draw={(counts) => <RailSubMenuItems view={view} counts={counts} />}
        />
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
