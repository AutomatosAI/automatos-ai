/**
 * PRD-292 §4.9 (US-207, D8) — the Command Center's period: the four the activity API accepts, read from `?period=`
 * (missing or unknown → 1d), shown only on the sections it changes, and written back into the same address with every
 * other parameter kept and the default left out.
 */
import { describe, expect, it } from 'vitest'

import {
  COMMAND_CENTER_PERIODS,
  DEFAULT_PERIOD,
  PERIOD_PARAM,
  isCommandCenterPeriod,
  periodDays,
  periodFromParam,
  periodHref,
  periodShownOn,
  periodWindowLabel,
} from '@/lib/command-center/period'
import { COMMAND_CENTER_SECTIONS } from '@/lib/command-center/sections'

describe('the periods', () => {
  it('are the four the activity API accepts, in the address as ?period=, 1d by default', () => {
    expect(COMMAND_CENTER_PERIODS).toEqual(['1d', '7d', '30d', '90d'])
    expect(DEFAULT_PERIOD).toBe('1d')
    expect(PERIOD_PARAM).toBe('period')
  })

  it('names each window as a card says it, and its length in days', () => {
    expect(COMMAND_CENTER_PERIODS.map(periodWindowLabel)).toEqual(['24h', '7d', '30d', '90d'])
    expect(COMMAND_CENTER_PERIODS.map(periodDays)).toEqual([1, 7, 30, 90])
  })
})

describe('periodFromParam', () => {
  it('reads each known period', () => {
    COMMAND_CENTER_PERIODS.forEach((period) => expect(periodFromParam(period)).toBe(period))
  })

  it('falls back to the default for a missing, empty or unknown value', () => {
    expect(periodFromParam(null)).toBe('1d')
    expect(periodFromParam(undefined)).toBe('1d')
    expect(periodFromParam('')).toBe('1d')
    expect(periodFromParam('2w')).toBe('1d')
    expect(periodFromParam('7D')).toBe('1d')
  })

  it('agrees with the type guard', () => {
    expect(isCommandCenterPeriod('30d')).toBe(true)
    expect(isCommandCenterPeriod('1y')).toBe(false)
    expect(isCommandCenterPeriod(null)).toBe(false)
  })
})

describe('periodShownOn', () => {
  it('is true on Summary and Activity only, the sections the period changes', () => {
    const shown = COMMAND_CENTER_SECTIONS.filter(periodShownOn)
    expect(shown).toEqual(['summary', 'activity'])
  })
})

describe('periodHref', () => {
  it('sets the period and keeps every other parameter', () => {
    const href = periodHref('/command-center/activity', new URLSearchParams('report=9&status=failed'), '30d')
    expect(href).toBe('/command-center/activity?report=9&status=failed&period=30d')
  })

  it('replaces a period already in the address', () => {
    expect(periodHref('/command-center', new URLSearchParams('period=7d&suggestion=a'), '90d')).toBe(
      '/command-center?period=90d&suggestion=a',
    )
  })

  it('leaves the parameter out for the default, so the plain address stays plain', () => {
    expect(periodHref('/command-center', new URLSearchParams('period=7d'), '1d')).toBe('/command-center')
    expect(periodHref('/command-center/activity', new URLSearchParams('period=7d&report=9'), '1d')).toBe(
      '/command-center/activity?report=9',
    )
  })

  it('works with no parameters at all', () => {
    expect(periodHref('/command-center', null, '7d')).toBe('/command-center?period=7d')
    expect(periodHref('/command-center', undefined, '1d')).toBe('/command-center')
  })
})
