/**
 * PRD-300 §5.2 — the marks every chart shares. These are the values the bar, line and area charts were drawn with
 * before the newer kinds came (14 Dec 2026): that look is the owner's design and is kept exactly (ruling 2), and every
 * newer kind reads its marks from here, so all fifteen kinds read as one family. Nothing here is copied elsewhere.
 * Pure.
 */
/** The height every chart's box keeps, whatever its kind: tiles side by side line up by it. */
export const CHART_HEIGHT = 190
export const GRID_LINES = 4
/** The widest a bar is drawn; the rest of its slot is air. */
export const BAR_MAX = 46
/** A bar's rounded end, at its data end only. */
export const BAR_RADIUS = 2
/** An area's wash: its colour at this opacity. */
export const AREA_FILL = 0.16
export const LINE_WIDTH = 2
/** The grid's dash. */
export const GRID_DASH = '2 3'
/** The width of the surface gap between touching marks (stacked segments, slices, cells). */
export const SURFACE_GAP = 2
/** A dot's radius (8 px across), and the radius of the target a pointer finds it by (24 px across). */
export const DOT_RADIUS = 4
export const HIT_RADIUS = 12
/** A row of bars across or of a funnel's stages. */
export const ROW_HEIGHT = 28
export const BORDER = 'hsl(var(--border))'
export const MUTED = 'hsl(var(--muted-foreground))'
export const FOREGROUND = 'hsl(var(--foreground))'
export const TICK = { fontSize: 10.5, fill: MUTED, className: 'font-mono' }
export const MARGIN = { top: 10, right: 56, bottom: 0, left: 0 }
export const COMPACT_MARGIN_RIGHT = 12
export const Y_AXIS_WIDTH = 40
export const END_LABEL_GAP = 6
export const END_LABEL_CHAR_PX = 7
export const END_LABEL_MAX_RIGHT = 112
export const END_LABEL_MAX_SHARE = 0.28
/** Solid, dashed, dotted, dash-dot, long dash: the second line and each after it differ without colour. */
export const SERIES_DASHES: readonly (string | undefined)[] = [undefined, '5 4', '1.5 3', '6 3 1.5 3', '10 4']
/** The hairline a pointer's place is marked by on lines and areas. */
export const CROSSHAIR = { stroke: BORDER, strokeWidth: 1 }
/** The band behind the bars under a pointer. */
export const BAR_HOVER = { fill: 'hsl(var(--muted))', fillOpacity: 0.5 }
/** Tile widths: narrow under 300 px (a quarter), medium to 520 (a third or a half), wide past it. */
export const NARROW_UNDER = 300
export const WIDE_FROM = 520
