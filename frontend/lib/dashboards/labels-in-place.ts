/**
 * PRD-300, editing in place (D24, 11 Dec 2026) — the words of the editor in place: its hint, the width chips and the
 * names of each part's controls. Split from ./labels.ts, which holds every other dashboard sentence; the same rules
 * hold (plain words, British spelling, a sentence with a name in it is a function).
 */
export const EDITING_HINT = 'Drag a part by its handle to move it, or use More. Pick its width on it, and click a title to change it.'
/** The words of the width chips on a part. */
export const WIDTH_WORDS = { quarter: 'Quarter', third: 'Third', half: 'Half', 'two-thirds': '2/3', full: 'Full' } as const
export const CHANGE_TITLE_HINT = 'Click to change it'
export const ITS_PLACE = 'Its place'
/** The handle that drags a part: "Drag “Orders” to move it". */
export function partHandle(name: string): string {
  return `Drag “${name}” to move it`
}
/** The width chips of a part. */
export function partWidths(name: string): string {
  return `Width of “${name}”`
}
/** The chart's kind chips. */
export function partKinds(name: string): string {
  return `Kind of chart of “${name}”`
}
/** The button that opens a part's less common fields. */
export function partMore(name: string): string {
  return `More for “${name}”`
}
/** The button that removes a part. */
export function partRemove(name: string): string {
  return `Remove “${name}”`
}
/** The button that asks Auto about a part. */
export function partAskAuto(name: string): string {
  return `Ask Auto about “${name}”`
}
