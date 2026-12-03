/**
 * PRD-290 §4.3 — the paging Recent activity and Reports share: "Show more" adds one page, read by offset, so a
 * page already shown is never asked again with a bigger limit (and never blanks while the next one loads).
 */

/** The page indexes to draw: always the first, then one per "Show more". */
export function pageIndexes(pages: number): readonly number[] {
  return Array.from({ length: Math.max(1, Math.floor(pages)) }, (_, index) => index)
}

/** True while the read holds rows beyond those of the pages up to this one. */
export function hasMoreAfter(offset: number, shown: number, total: number): boolean {
  return shown > 0 && offset + shown < total
}
