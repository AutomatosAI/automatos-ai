'use client'

/**
 * PRD-291 §4.10 — an entry with sub-entries in an open menu (Studio's sidebar, the classic rail
 * expanded, the classic phone menu): the entry's name as the menu draws it, a chevron that only
 * opens or closes the group, and the sub-entries indented under it, each a link.
 *
 * One implementation for the three menus; each passes its own look (class names: Studio's `.sh-*`
 * rules, Tailwind tokens for the classic menus). The list stays in the page while closed, `hidden`,
 * so the chevron's `aria-controls` always names it.
 *
 * PRD-292 §4.4: Command Centre's Summary, Questions and Watchlist carry a count, read only while
 * the group is open (sub-entry-counts.tsx).
 */
import Link from 'next/link'
import { useId, type ReactNode } from 'react'
import { ChevronDown, ChevronRight } from 'lucide-react'

import { cn } from '@/lib/utils'
import { CURRENT_SECTION_NOTE, groupToggleName, subEntryLinkName } from './copy'
import { countFor, type SubEntryCounts } from './counts'
import type { NavEntryView } from './model'
import { SubEntryCountsScope, SubEntryText } from './sub-entry-counts'
import type { SetGroupOpen } from './use-open-choices'

export interface SubEntryLook {
  /** The row holding the entry's name and the chevron. */
  readonly row: string
  readonly toggle: string
  readonly toggleIcon: string
  readonly list: string
  readonly item: string
  /** Added to the sub-entry that is the page. */
  readonly itemPage: string
  /** Added to every other sub-entry. */
  readonly itemRest: string
  /** PRD-292 §4.4: the small muted pill holding a sub-entry's count, after its label. */
  readonly count: string
}

/** Heard, not seen, after the name of an entry holding the page (the eye sees its own mark). */
export function CurrentSectionNote({ holdsPage }: { holdsPage: boolean }) {
  if (!holdsPage) return null
  return <span className="sr-only">{`, ${CURRENT_SECTION_NOTE}`}</span>
}

interface SubEntryToggleProps {
  readonly label: string
  readonly open: boolean
  readonly controls: string
  readonly look: SubEntryLook
  readonly onToggle: (open: boolean) => void
}

/** The chevron: a real button that opens or closes the group and goes nowhere. */
function SubEntryToggle({ label, open, controls, look, onToggle }: SubEntryToggleProps) {
  const Chevron = open ? ChevronDown : ChevronRight
  const name = groupToggleName(label, open)
  return (
    <button
      type="button"
      className={look.toggle}
      aria-expanded={open}
      aria-controls={controls}
      aria-label={name}
      title={name}
      onClick={() => onToggle(!open)}
    >
      <Chevron className={look.toggleIcon} aria-hidden />
    </button>
  )
}

interface SubEntryListProps {
  readonly id: string
  readonly view: NavEntryView
  readonly look: SubEntryLook
  readonly onNavigate?: () => void
}

interface SubEntryItemsProps extends Omit<SubEntryListProps, 'id'> {
  readonly counts: SubEntryCounts
}

/** Each sub-entry as a link, with its count when it has one. */
function SubEntryItems({ view, look, onNavigate, counts }: SubEntryItemsProps) {
  return (
    <>
      {view.subEntries.map(({ child, isPage }) => {
        const count = countFor(counts, child.id)
        return (
          <li key={child.id}>
            <Link
              href={child.href}
              className={cn(look.item, isPage ? look.itemPage : look.itemRest)}
              aria-current={isPage ? 'page' : undefined}
              aria-label={subEntryLinkName(child.label, child.id, count)}
              onClick={onNavigate}
            >
              <SubEntryText child={child} count={count} countClassName={look.count} />
            </Link>
          </li>
        )
      })}
    </>
  )
}

/** The sub-entries, indented under their entry; the one that is the page has the fill. */
function SubEntryList({ id, view, look, onNavigate }: SubEntryListProps) {
  return (
    <ul id={id} className={look.list} hidden={!view.open}>
      <SubEntryCountsScope
        entryId={view.entry.id}
        shown={view.open}
        draw={(counts) => <SubEntryItems view={view} look={look} onNavigate={onNavigate} counts={counts} />}
      />
    </ul>
  )
}

interface SubEntryGroupProps {
  readonly view: NavEntryView
  /** The entry's name, as the menu draws it: a link to `view.href` that also opens the group. */
  readonly name: ReactNode
  readonly look: SubEntryLook
  readonly onOpenChange: SetGroupOpen
  /** Called when a sub-entry is followed (the classic menus close or fold on it). */
  readonly onNavigate?: () => void
}

/** The whole group: the name and its chevron on one row, the sub-entries under them. */
export function SubEntryGroup({ view, name, look, onOpenChange, onNavigate }: SubEntryGroupProps) {
  const listId = useId()
  return (
    <div>
      <div className={look.row}>
        {name}
        <SubEntryToggle
          label={view.entry.label}
          open={view.open}
          controls={listId}
          look={look}
          onToggle={(open) => onOpenChange(view.entry.id, open)}
        />
      </div>
      <SubEntryList id={listId} view={view} look={look} onNavigate={onNavigate} />
    </div>
  )
}
