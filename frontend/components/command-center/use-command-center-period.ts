'use client'

import { useCallback } from 'react'
import { usePathname, useRouter, useSearchParams } from 'next/navigation'

import { COMMAND_CENTER_HREF } from '@/lib/command-center/sections'
import {
  PERIOD_PARAM,
  periodFromParam,
  periodHref,
  type CommandCenterPeriod,
} from '@/lib/command-center/period'

export interface CommandCenterPeriodState {
  readonly period: CommandCenterPeriod
  readonly setPeriod: (next: CommandCenterPeriod) => void
}

/**
 * PRD-292 §4.9 (US-207, D8) — the period the address names (`?period=`), in both styles. Choosing one replaces the
 * address in place (Back does not step through periods), keeps every other parameter and the scroll position, and
 * leaves the parameter out for the default.
 */
export function useCommandCenterPeriod(): CommandCenterPeriodState {
  const router = useRouter()
  const pathname = usePathname()
  const params = useSearchParams()
  const period = periodFromParam(params?.get(PERIOD_PARAM))

  const setPeriod = useCallback(
    (next: CommandCenterPeriod) => {
      router.replace(periodHref(pathname ?? COMMAND_CENTER_HREF, params, next), { scroll: false })
    },
    [router, pathname, params],
  )

  return { period, setPeriod }
}
