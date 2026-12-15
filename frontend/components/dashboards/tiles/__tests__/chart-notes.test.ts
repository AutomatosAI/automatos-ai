/**
 * PRD-300, more chart kinds (14 Dec 2026), review fix — the footer under a chart that draws fewer figures than it holds.
 * A scatter's "Showing N of total" reads the feed's `total`, which is one feed's: said only when the chart has one
 * series. A heatmap's "Showing N of M columns" is said only for date columns cut to the newest; weekdays and hours are
 * never cut, so they never carry it.
 */
import { describe, expect, it } from 'vitest'

import { showing } from '@/lib/dashboards/labels'
import { showingColumns } from '@/lib/dashboards/labels-chart-view'

import { chartNoteOf } from '../chart-notes'

const shops = (label: string) => ({ label, points: [{ x: 12, y: 340 }, { x: 3, y: 90 }] })
const FEED = { total: 40 }

function heatOf(columns: readonly string[]) {
  return [{ label: 'Orders', points: columns.map((x, at) => ({ x, group: 'All', y: at })) }]
}

describe('the scatter’s footer', () => {
  it('says how many of the feed’s points it shows when the chart has one series', () => {
    expect(chartNoteOf('scatter', [shops('North')], 600, FEED)).toBe(showing(2, 40))
    expect(chartNoteOf('scatter', [shops('North')], 600, { total: 2 })).toBeNull()
  })

  it('says nothing when the chart has more than one series', () => {
    expect(chartNoteOf('scatter', [shops('North'), shops('South')], 600, FEED)).toBeNull()
  })
})

describe('the heatmap’s footer', () => {
  it('says how many date columns a narrow tile shows', () => {
    const october = Array.from({ length: 31 }, (_unused, at) => `2026-10-${String(at + 1).padStart(2, '0')}`)
    expect(chartNoteOf('heatmap', heatOf(october), 120, null)).toBe(showingColumns(5, 31))
  })

  it('says nothing for hours, which are all kept however narrow the tile', () => {
    const hours = Array.from({ length: 24 }, (_unused, at) => `${String(at).padStart(2, '0')}:00`)
    expect(chartNoteOf('heatmap', heatOf(hours), 120, null)).toBeNull()
  })
})
