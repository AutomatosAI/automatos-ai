/**
 * PRD-300, the "Tell Auto" bar — the sizes the design gives its controls, through the theme's roles only. On a phone
 * (A9) every control is 44 px high; from the small breakpoint up, as the design's desktop frames: Send, Stop, Keep and
 * Undo 36, the quiet buttons 32, a tile chip 28, an example chip 34.
 */
export const BAR_CONTROL = 'h-11 gap-1.5 rounded-[10px] px-3.5 text-[13px] sm:h-9'
export const QUIET_CONTROL =
  'inline-flex h-11 items-center gap-1.5 rounded-lg px-2.5 text-[12.5px] text-muted-foreground hover:bg-secondary hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring aria-pressed:bg-accent/15 aria-pressed:text-foreground sm:h-8'
export const BAR_ICON_SIZE = 'h-4 w-4'
export const TILE_CHIP =
  'inline-flex h-11 max-w-[240px] items-center gap-1 rounded-lg border border-accent bg-accent/15 pl-2.5 pr-1 text-[12.5px] text-foreground sm:h-7'
export const EXAMPLE_CHIP =
  'inline-flex h-11 flex-none items-center whitespace-nowrap rounded-full border border-border bg-card px-3.5 text-[13px] text-foreground hover:bg-secondary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring sm:h-[34px]'
export const DOCK_CARD = 'rounded-[14px] border border-border bg-card px-4 py-3.5 text-[13.5px] shadow-sm'
