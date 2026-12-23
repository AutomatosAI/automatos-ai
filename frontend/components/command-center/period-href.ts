/**
 * PRD-292 §4.9 (US-207) — a link into a Command Center section that keeps the page's period where the section shows
 * it. The period lives in the address (`?period=`, use-command-center-period.ts), so a link from Summary to Activity
 * carries it and the two show the same window; a link to a section the period does not change (Board, Calendar…)
 * carries none. The default period is left out, as the address leaves it out (`periodHref`).
 */
import { periodFromParam, periodHref, periodShownOn } from '@/lib/command-center/period'
import { sectionHref, type CommandCenterSection } from '@/lib/command-center/sections'

/** `section`'s address, with the period when the section shows it and it is not the default. */
export function sectionHrefKeepingPeriod(section: CommandCenterSection, period: string): string {
  const address = sectionHref(section)
  return periodShownOn(section) ? periodHref(address, null, periodFromParam(period)) : address
}
