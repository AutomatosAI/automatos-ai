'use client'

/**
 * PRD-292 §4.8 — Activity opens filtered by the status its address names: the Errors card links to
 * `/command-center/activity?status=failed`. Both styles' Activity (Studio's `activity-tab.tsx`, Classic's
 * `activity/activity-feed.tsx`) start with that filter when the value is one their filter offers; any other value is
 * ignored. Changing the filter afterwards does not write the address; a change of the address (the Errors card clicked
 * while on Activity, Back, Forward) sets the filter again.
 */
import { useSearchParams } from 'next/navigation'

/** The query parameter that names Activity's status filter. */
export const ACTIVITY_STATUS_PARAM = 'status'

/** The status the address names, when it is one of `offered`; else null. */
export function statusFromAddress(
  params: Pick<URLSearchParams, 'get'> | null | undefined,
  offered: readonly string[],
): string | null {
  const value = params?.get(ACTIVITY_STATUS_PARAM) ?? null
  return value !== null && offered.includes(value) ? value : null
}

/** The address's status filter for an Activity whose filter offers `offered`. Read on each render. */
export function useAddressStatus(offered: readonly string[]): string | null {
  return statusFromAddress(useSearchParams(), offered)
}
