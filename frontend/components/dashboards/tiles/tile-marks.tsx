'use client'

/**
 * PRD-300, the "Tell Auto" bar (A3, A4, A8) — how a tile shows what the bar is doing with it, each in words, never by
 * colour alone, through the theme's roles only:
 * - attached to the next sentence: an `accent` outline and "Attached to Auto";
 * - while Auto works on it: a sheen that crosses it every 1.6 s and "Changing"; with reduced motion, a still diagonal
 *   hatch and the same tag;
 * - after Auto's answer: "Changed" (`accent`), "New" (`success`), "Leaving" (`destructive`, the tile faded until Keep
 *   or Undo);
 * - kept and not saved: "Changed, not saved" or "Added, not saved" (`warning`). A part in the page's `changedIds`
 *   with no mark of its own is drawn as kept.
 * While "Attach a tile" waits, a click on the tile (or Enter on it) attaches it.
 */
import type { KeyboardEvent, MouseEvent } from 'react'

import { CHANGED_NOT_SAVED, SELECTED } from '@/lib/dashboards/labels'
import {
  ADDED_NOT_SAVED,
  ATTACHED_TO_AUTO,
  MARK_CHANGED,
  MARK_CHANGING,
  MARK_LEAVING,
  MARK_NEW,
} from '@/lib/dashboards/labels-tell-auto'
import { cn } from '@/lib/utils'

import type { TileContextValue, TileMark } from './tile-context'

interface MarkLook {
  readonly words: string
  readonly frame: string
  readonly tag: string
}

const ACCENT_FRAME = 'border-accent ring-1 ring-accent'
const ACCENT_TAG = 'bg-accent text-accent-foreground'
const KEPT_FRAME = 'border-[1.5px] border-dashed border-warning'
const KEPT_TAG = 'bg-warning text-warning-foreground'

const LOOKS: Readonly<Record<TileMark, MarkLook>> = {
  changing: { words: MARK_CHANGING, frame: ACCENT_FRAME, tag: ACCENT_TAG },
  changed: { words: MARK_CHANGED, frame: ACCENT_FRAME, tag: ACCENT_TAG },
  new: { words: MARK_NEW, frame: 'border-success ring-1 ring-success', tag: 'bg-success text-success-foreground' },
  leaving: { words: MARK_LEAVING, frame: 'border-destructive ring-1 ring-destructive opacity-60', tag: 'bg-destructive text-destructive-foreground' },
  kept: { words: CHANGED_NOT_SAVED, frame: KEPT_FRAME, tag: KEPT_TAG },
  kept_new: { words: ADDED_NOT_SAVED, frame: KEPT_FRAME, tag: KEPT_TAG },
}

const TAG = 'inline-flex h-[22px] items-center rounded-full px-2 text-[11px] font-medium'

/** What the page says about one tile. */
export interface TileMarks {
  readonly mark: TileMark | null
  readonly attached: boolean
  readonly selected: boolean
}

export function marksOf(page: TileContextValue, componentId: string): TileMarks {
  const own = page.marks?.get(componentId) ?? null
  return {
    mark: own ?? (page.changedIds.has(componentId) ? 'kept' : null),
    attached: page.attachedIds?.has(componentId) ?? false,
    selected: page.selectedId === componentId,
  }
}

/** The tile's outline for its marks: selected over attached over its mark. */
export function frameClass({ mark, attached, selected }: TileMarks): string | undefined {
  if (selected) return 'border-[1.5px] border-solid border-primary'
  if (attached) return ACCENT_FRAME
  return mark === null ? undefined : LOOKS[mark].frame
}

/** The tags above the tile, as words. */
export function MarkTags({ mark, attached, selected }: TileMarks) {
  if (mark === null && !attached && !selected) return null
  return (
    <div className="absolute -top-2.5 left-3 z-[1] flex gap-1.5">
      {mark !== null && <span className={cn(TAG, LOOKS[mark].tag)}>{LOOKS[mark].words}</span>}
      {attached && <span className={cn(TAG, 'border border-accent bg-card text-foreground')}>{ATTACHED_TO_AUTO}</span>}
      {selected && <span className={cn(TAG, 'bg-primary text-primary-foreground')}>{SELECTED}</span>}
    </div>
  )
}

/** The moving sheen of a tile Auto is changing, or its still hatch where motion is reduced. Says nothing itself. */
export function Sheen({ className }: { className?: string }) {
  return (
    <span
      aria-hidden
      data-testid="sheen"
      className={cn(
        'pointer-events-none absolute inset-0 rounded-[inherit]',
        'motion-safe:animate-sheen motion-safe:bg-[linear-gradient(110deg,transparent_35%,hsl(var(--accent)/0.16)_50%,transparent_65%)] motion-safe:bg-[length:250%_100%]',
        'motion-reduce:bg-[repeating-linear-gradient(135deg,hsl(var(--accent)/0.12)_0_6px,transparent_6px_12px)]',
        className,
      )}
    />
  )
}

const ENTER = 'Enter'
const SPACE = ' '

export interface PickProps {
  readonly 'data-picking'?: boolean
  readonly onClick?: (event: MouseEvent<HTMLElement>) => void
  readonly onKeyDown?: (event: KeyboardEvent<HTMLElement>) => void
  readonly className?: string
}

const NO_PICK: PickProps = Object.freeze({})

/** While "Attach a tile" waits: the tile's own click and keys attach it (a click on one of its buttons does not). */
export function pickProps(page: TileContextValue, componentId: string): PickProps {
  const pick = page.onPickTile
  if (pick === undefined) return NO_PICK
  return {
    'data-picking': true,
    onClick: (event: MouseEvent<HTMLElement>) => {
      if (!(event.target instanceof Element) || event.target.closest('button') === null) pick(componentId)
    },
    onKeyDown: (event: KeyboardEvent<HTMLElement>) => {
      if (event.target !== event.currentTarget || (event.key !== ENTER && event.key !== SPACE)) return
      event.preventDefault()
      pick(componentId)
    },
    className: 'cursor-pointer hover:border-accent',
  }
}
