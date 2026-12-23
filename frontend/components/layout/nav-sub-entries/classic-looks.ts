/**
 * PRD-291 §4.10 — the classic menus' look for a group's chevron and sub-entries, on the tokens
 * their rows already use (the fill `bg-primary/10` with its border, `hover:bg-secondary/40`). The
 * classes live under components/, so Tailwind's content scan sees them.
 */
import type { SubEntryLook } from './sub-entry-group'

const ROW = 'flex items-center gap-1'
const TOGGLE = 'shrink-0 inline-flex items-center justify-center rounded-lg text-muted-foreground hover:bg-secondary/40 hover:text-foreground transition-colors'
const LIST = 'ml-6 mt-0.5 mb-1 pl-3 border-l border-border/50 space-y-0.5'
const ITEM = 'flex items-center w-full rounded-xl text-sm transition-all duration-220'
const ITEM_PAGE = 'bg-primary/10 border border-primary/20 font-semibold text-foreground'
const ITEM_REST = 'font-medium text-muted-foreground hover:bg-secondary/40 hover:text-foreground'
/** PRD-292 §4.4: a sub-entry's count, a small muted pill after its label. */
const COUNT = 'ml-auto shrink-0 rounded-full bg-secondary/60 px-2 text-xs font-semibold tabular-nums text-muted-foreground'

/** The classic rail, expanded (256 wide). */
export const CLASSIC_RAIL_SUB_LOOK: SubEntryLook = {
  row: ROW,
  toggle: `${TOGGLE} w-8 h-8`,
  toggleIcon: 'w-4 h-4',
  list: LIST,
  item: `${ITEM} px-3 py-1.5`,
  itemPage: ITEM_PAGE,
  itemRest: ITEM_REST,
  count: COUNT,
}

/** The classic phone menu: 48-pixel sub-entry rows and a 44-pixel chevron, tapped with a thumb. */
export const CLASSIC_PHONE_SUB_LOOK: SubEntryLook = {
  row: ROW,
  toggle: `${TOGGLE} w-11 h-11 active:bg-secondary/60`,
  toggleIcon: 'w-5 h-5',
  list: LIST,
  item: `${ITEM} px-4 py-3 min-h-[48px]`,
  itemPage: ITEM_PAGE,
  itemRest: `${ITEM_REST} active:bg-secondary/60`,
  count: `${COUNT} py-0.5`,
}
