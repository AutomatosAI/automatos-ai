/**
 * PRD-291 §4.9a (D30), shared by PRD-293 US-401 — the parts a page's body (an agent's tab, a Settings section)
 * is laid out with. A body is laid out from its own width, never the window's: the app's sidebar may be open
 * or closed and a page's list shown or hidden, so nothing here (and nothing inside a body) uses a viewport
 * breakpoint class to arrange columns. Two columns sit side by side when the body has room for both and stack,
 * in document order, when it has not: by flex-wrap (TabColumns) or by an auto-fit / auto-fill grid (TabPair,
 * TileGrid). These parts draw no colour.
 *
 * Sizes: the defaults are the agent page's. A page with other sizes passes them as CSS lengths (the side
 * column's basis, the gap between the columns, the space between cards, the body's padding); a given size is
 * an inline style and replaces the default class, so the rule that decides stacking stays the same.
 */
import type { CSSProperties, ReactNode } from 'react'

import { cn } from '@/lib/utils'

/** The widest a body grows, so a line of cards does not run across a very wide monitor. */
const TAB_BODY_MAX_WIDTH_CLASS = 'max-w-[1600px]'
/** The body's box without its padding: for a page that passes its own. */
const TAB_BODY_BOX_CLASS = `w-full ${TAB_BODY_MAX_WIDTH_CLASS} flex-1`

/**
 * The box every tab is drawn in (the shell's; a tab does not use it). The page's padding, as wide as the area
 * beside the agent list, up to the named maximum. Left-aligned, under the head and the tab row.
 */
export const TAB_BODY_CLASS = `${TAB_BODY_BOX_CLASS} px-4 pb-16 pt-8 md:px-10`

export interface TabBodyProps {
  readonly children: ReactNode
  /** The body's padding, a CSS `padding` value ('32px', '0 32px 40px'); the agent page's by default. */
  readonly padding?: string
  /** Classes added to the box (merged). */
  readonly className?: string
  readonly testId?: string
}

/** The box a page's body is drawn in: `TAB_BODY_CLASS`, or the same box with the padding given. */
export function TabBody({ children, padding, className, testId }: TabBodyProps) {
  const own = padding === undefined
  return (
    <div className={cn(own ? TAB_BODY_CLASS : TAB_BODY_BOX_CLASS, className)} style={own ? undefined : { padding }} data-testid={testId}>
      {children}
    </div>
  )
}

/** Holds a paragraph or a hint to a readable measure (65 characters), however wide its column is. */
export const READABLE_CLASS = 'max-w-prose'

/**
 * The gap between a tab's main and side columns, across and, when they stack, down; and between the sections
 * inside each column, so a stacked tab reads as one column of evenly spaced sections.
 */
const COLUMNS_GAP_CLASS = 'gap-10'
/** Each column stacks its sections. */
const AREA_STACK_CLASS = 'flex flex-col'
/** The gap between the areas of a pair, across and down: two sections, or two fields of one form. */
const PAIR_GAP_CLASS = { section: 'gap-8', field: 'gap-5' } as const
/** The gap between tiles. */
const TILE_GAP_CLASS = 'gap-3'

/**
 * The main column: a zero basis and a very large grow, so it takes all the room the side does not, with a
 * minimum of 55% of the tab. When the main could not keep that share beside the side, the side wraps to a row
 * of its own. The percentage minimum replaces flex's content-sized minimum, so long content cannot widen it.
 */
const MAIN_AREA_CLASS = 'min-w-[55%] grow-[9999] basis-0'
/** The widest the main column grows when it has no side: a card on its own, not a card across the whole tab. */
const MAIN_ALONE_MAX_CLASS = 'max-w-[48rem]'
/**
 * The main column with no side: it fills the tab up to that cap. No percentage minimum here, since a minimum
 * wider than the cap would win over it.
 */
const MAIN_ALONE_CLASS = `min-w-0 grow basis-0 ${MAIN_ALONE_MAX_CLASS}`
/** The side column: a fixed basis; it grows only to fill a row of its own once wrapped. */
const SIDE_AREA_CLASS = 'min-w-0 grow'
/** The side column's basis: `narrow` for facts and actions, `wide` for rows with a description and a switch. */
const SIDE_BASIS_CLASS = { narrow: 'basis-[22rem]', wide: 'basis-[28rem]' } as const

/** The smallest an area of a pair is before the pair stacks: a section needs more room than a form field. */
const PAIR_MIN_WIDTH = { section: '26rem', field: '15rem' } as const
/** The smallest a tile is, by size. */
const TILE_MIN_WIDTH = { xsmall: '10rem', small: '15rem', medium: '20rem', large: '24rem' } as const

/** Equal tracks no narrower than `min` (or the whole width, when that is less): as many as fit. */
function fluidTracks(repeat: 'auto-fit' | 'auto-fill', min: string): string {
  return `repeat(${repeat}, minmax(min(100%, ${min}), 1fr))`
}

/** A gap: the default class, or the given length as an inline style in its place. */
function gapOf(size: string | undefined): { readonly className: string; readonly style: CSSProperties | undefined } {
  return size === undefined ? { className: COLUMNS_GAP_CLASS, style: undefined } : { className: '', style: { gap: size } }
}

export type TabSideWidth = keyof typeof SIDE_BASIS_CLASS
export type TileSize = keyof typeof TILE_MIN_WIDTH
export type TabPairOf = keyof typeof PAIR_MIN_WIDTH

export interface TabColumnsProps {
  /** What the person edits. */
  readonly main: ReactNode
  /**
   * What they read or do once: facts, the last result, Share, Delete. `null` (or `undefined`) when the tab has
   * nothing for the side at the moment: no side area is drawn, and the main keeps its place and its state.
   */
  readonly side: ReactNode | null
  /** `'end'` (default): main first and on the left. `'start'`: side first and on the left, and on top stacked. */
  readonly sideAt?: 'end' | 'start'
  /** `'narrow'` (default, 22rem) for facts and actions; `'wide'` (28rem) for rows with a description and a switch. */
  readonly sideWidth?: TabSideWidth
  /** The side column's basis as a CSS length ('296px'); replaces `sideWidth`'s when given. */
  readonly sideBasis?: string
  /** The gap between the two columns, across and, stacked, down, as a CSS length; 2.5rem (`gap-10`) by default. */
  readonly gap?: string
  /** The space between the cards (sections) inside each column, as a CSS length; the columns' gap by default. */
  readonly cardGap?: string
  /** The container's test id; `tab-columns` by default. */
  readonly testId?: string
}

/**
 * A tab's main and side columns, side by side when the tab has room for both, stacked when it has not. Each
 * column stacks the sections given to it with the tab's section gap: pass sections, not a wrapper of them.
 * Document order is reading order (no CSS `order`): with `sideAt='end'` the main comes first, with `'start'`
 * the side does, so keyboard and screen-reader order follow what is seen.
 *
 * Pass `side={null}` when the tab has nothing for the side: the same container is drawn with only the main
 * area, held to a card's width (`MAIN_ALONE_MAX_CLASS`), and no side area. The container and the keyed main
 * area keep their place, so React keeps the main mounted (its fields, focus and reads) when a side appears or
 * goes. Do not branch between TabColumns and another wrapper for that case, or the main remounts.
 *
 * Whatever the sizes, the side wraps under the main when the main could not keep 55% of the container's own
 * width beside it.
 */
export function TabColumns(props: TabColumnsProps) {
  const { main, side, sideAt = 'end', sideWidth = 'narrow', sideBasis, gap, cardGap, testId = 'tab-columns' } = props
  const hasSide = side !== null && side !== undefined
  const columnsGap = gapOf(gap)
  const cardsGap = gapOf(cardGap ?? gap)
  const mainArea = (
    <div key="main" className={cn(AREA_STACK_CLASS, cardsGap.className, hasSide ? MAIN_AREA_CLASS : MAIN_ALONE_CLASS)}
      style={cardsGap.style} data-testid="tab-main">
      {main}
    </div>
  )
  const sideBasisClass = sideBasis === undefined ? SIDE_BASIS_CLASS[sideWidth] : ''
  const sideStyle = sideBasis === undefined ? cardsGap.style : { ...cardsGap.style, flexBasis: sideBasis }
  // Always an array of keyed areas, with or without the side, so the main area is the same child either way.
  const areas = hasSide
    ? [mainArea, (
      <div key="side" className={cn(AREA_STACK_CLASS, cardsGap.className, SIDE_AREA_CLASS, sideBasisClass)} style={sideStyle}
        data-testid="tab-side">
        {side}
      </div>
    )]
    : [mainArea]
  return (
    <div className={cn('flex w-full flex-wrap items-start', columnsGap.className)} style={columnsGap.style} data-testid={testId}>
      {sideAt === 'start' ? [...areas].reverse() : areas}
    </div>
  )
}

export interface TabPairProps {
  /** Two or more areas, each one child. */
  readonly children: ReactNode
  /** What is paired: `'section'` (default, each at least 26rem) or `'field'`, two fields of one form (15rem). */
  readonly of?: TabPairOf
  /** The grid's test id; `tab-pair` by default. */
  readonly testId?: string
}

/**
 * Equal areas side by side when each can have its minimum width, stacked in document order otherwise. For two
 * sections of the same weight (Activity's Recent activity beside Reports, Asks beside Replies in rooms), and,
 * with `of="field"`, for two fields of one form (a name beside a job title), which need less room each.
 */
export function TabPair({ children, of = 'section', testId = 'tab-pair' }: TabPairProps) {
  return (
    <div className={`grid w-full items-start ${PAIR_GAP_CLASS[of]}`}
      style={{ gridTemplateColumns: fluidTracks('auto-fit', PAIR_MIN_WIDTH[of]) }} data-testid={testId}>
      {children}
    </div>
  )
}

export interface TileGridProps {
  readonly children: ReactNode
  /**
   * The smallest tile: `xsmall` 10rem (a picker of short labels inside a side column), `small` 15rem,
   * `medium` 20rem (default), `large` 24rem.
   */
  readonly tile?: TileSize
  /** `'ul'` when the children are `<li>` rows; `'div'` by default. */
  readonly as?: 'div' | 'ul'
  /** Classes added to the grid (merged, so a caller's gap replaces the default one). */
  readonly className?: string
  /** The grid's test id; `tile-grid` by default. */
  readonly testId?: string
}

/**
 * Tiles that fill the width they are given: as many columns as fit at the tile's minimum, equal widths. For a
 * list of personas, apps, skills or numbers.
 */
export function TileGrid({ children, tile = 'medium', as: Tag = 'div', className, testId = 'tile-grid' }: TileGridProps) {
  return (
    <Tag className={cn('grid w-full', TILE_GAP_CLASS, className)}
      style={{ gridTemplateColumns: fluidTracks('auto-fill', TILE_MIN_WIDTH[tile]) }} data-testid={testId}>
      {children}
    </Tag>
  )
}
