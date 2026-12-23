/**
 * PRD-300, the "Tell Auto" bar (A3) — what the bar marks and counts as changed and not saved. Taking rows apart is
 * never a change: a dashboard still in rows is compared as the editor lays it out (by width), so a label changed by
 * hand marks that one tile and counts one, whatever the rows around it.
 */
import { describe, expect, it } from 'vitest'

import { WORKED_DOCUMENT } from '@/lib/dashboards/__tests__/fixtures'
import { setLabel } from '@/lib/dashboards/edit'
import { flattenRows } from '@/lib/dashboards/width-edit'

import { barView } from '../bar-view'

const TILE = 'orders_count'
const LAID_OUT = flattenRows(WORKED_DOCUMENT).message
const BY_HAND = setLabel(LAID_OUT, TILE, 'Orders by hand').message

describe('what the bar counts as kept and not saved', () => {
  it('marks only the tile a label was changed on by hand, though the shown version has a row', () => {
    const view = barView({ shown: LAID_OUT, held: BY_HAND, open: null, card: null })
    expect(view.kept).toBe(1)
    expect([...view.marks.keys()]).toEqual([TILE])
    expect(view.marks.get(TILE)).toBe('kept')
  })

  it('counts nothing for a draft that is the shown version with its rows still in them', () => {
    const view = barView({ shown: LAID_OUT, held: WORKED_DOCUMENT, open: null, card: null })
    expect(view.kept).toBe(0)
    expect(view.marks.size).toBe(0)
  })

  it('counts a label changed on a draft that still has its rows as that one tile', () => {
    const rowed = setLabel(WORKED_DOCUMENT, TILE, 'Orders by Auto').message
    const view = barView({ shown: LAID_OUT, held: rowed, open: null, card: null })
    expect([...view.marks.keys()]).toEqual([TILE])
    expect(view.kept).toBe(1)
  })
})
