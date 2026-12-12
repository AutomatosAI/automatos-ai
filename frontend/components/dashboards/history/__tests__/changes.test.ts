/**
 * PRD-300 US-217 — the compare route's changes in words under the frame's four groups, a version's number, and which
 * comparison a version's Compare opens (the route compares only the shown version with the one before it, or with
 * the one that waits).
 */
import { describe, expect, it } from 'vitest'

import { WORKED_DOCUMENT } from '@/lib/dashboards/__tests__/fixtures'
import { GROUPED_DOCUMENT } from '@/lib/dashboards/__tests__/section-fixtures'
import { addStatusTone } from '@/lib/dashboards/tone-edit'
import { flattenRows, moveTo, setWidth } from '@/lib/dashboards/width-edit'
import { addHeading, removePart, setFeedEvery, setLabel } from '@/lib/dashboards/edit'
import {
  NEW_HEADING_TEXT,
  PART_WORDS,
  partChanged,
  partListed,
  partNamed,
  refreshChangedFor,
} from '@/lib/dashboards/labels'

import { comparisonOf, historyOf } from '../../edit/__tests__/edit-fixtures'
import { changeGroups } from '../changes'
import { compareFor, versionNumberOf } from '../versions'

const SHOWN = { version: 'v-3', status: 'shown', document: WORKED_DOCUMENT }

describe('changeGroups', () => {
  it('names what was changed, added and removed, and says which settings changed', () => {
    const relabelled = setLabel(WORKED_DOCUMENT, 'orders_count', 'Orders by week').message
    const right = removePart(addHeading(relabelled).message, 'latest').message
    const comparison = comparisonOf(SHOWN, { version: 'v-4', status: 'waiting', document: right }, [
      { component: 'heading_1', change: 'added', props: [] },
      { component: 'latest', change: 'removed', props: [] },
      { component: 'orders_count', change: 'changed', props: ['label'] },
      { component: 'root', change: 'changed', props: ['children'] },
    ])
    expect(changeGroups(comparison)).toEqual({
      sources: [],
      changed: [
        partChanged(partNamed('Orders by week', PART_WORDS.Stat), 'label'),
        partChanged(PART_WORDS.Stack, 'order of its parts'),
      ],
      added: [partListed(partNamed(NEW_HEADING_TEXT, PART_WORDS.Heading))],
      removed: [partListed(partNamed('Latest orders', PART_WORDS.Table))],
    })
  })

  it('says how often the tiles of a source refresh changed, naming them', () => {
    const right = setFeedEvery(WORKED_DOCUMENT, 'orders', 900).message
    const comparison = comparisonOf(SHOWN, { version: 'v-4', status: 'waiting', document: right }, [
      { component: '(page)', change: 'changed', props: ['feeds'] },
    ])
    const tiles = `${partNamed('Orders since Monday', PART_WORDS.Stat)} and ${partNamed('Latest orders', PART_WORDS.Table)}`
    expect(changeGroups(comparison).sources).toEqual([refreshChangedFor(tiles)])
  })

  it('says a list’s status colours changed in words (D22)', () => {
    const right = addStatusTone(GROUPED_DOCUMENT, 'latest_list', 'Overdue', 'bad').message
    const comparison = comparisonOf({ ...SHOWN, document: GROUPED_DOCUMENT }, { version: 'v-4', status: 'waiting', document: right }, [
      { component: 'latest_list', change: 'changed', props: ['tones'] },
    ])
    expect(changeGroups(comparison).changed).toEqual([partChanged(partNamed('Latest orders', PART_WORDS.List), 'status colours')])
  })

  it('says a part’s width and its place on the dashboard changed in words (D23)', () => {
    const flat = flattenRows(WORKED_DOCUMENT).message
    const moved = moveTo(setWidth(flat, 'orders_count', 'quarter').message, 'orders_count', 'root', 0).message
    const right = setWidth(moved, 'tasks_chart', 'full').message
    const comparison = comparisonOf({ ...SHOWN, document: flat }, { version: 'v-4', status: 'waiting', document: right }, [
      { component: 'orders_count', change: 'changed', props: ['place', 'width'] },
      { component: 'tasks_chart', change: 'changed', props: ['width'] },
    ])
    expect(changeGroups(comparison).changed).toEqual([
      partChanged(partNamed('Orders since Monday', PART_WORDS.Stat), 'place on the dashboard and width'),
      partChanged(partNamed('Tasks by status', PART_WORDS.Chart), 'width'),
    ])
  })

  it('leaves every group empty when nothing changed, for the screen to say "Nothing."', () => {
    const comparison = comparisonOf(SHOWN, { version: 'v-4', status: 'waiting', document: WORKED_DOCUMENT }, [])
    expect(changeGroups(comparison)).toEqual({ sources: [], changed: [], added: [], removed: [] })
  })
})

describe('a version in the history', () => {
  const rows = historyOf()

  it('is numbered from the oldest, which is version 1', () => {
    expect(rows.map((row) => versionNumberOf(rows, row.version))).toEqual([4, 3, 2, 1])
    expect(versionNumberOf(rows, 'not-there')).toBeNull()
    expect(versionNumberOf(rows, null)).toBeNull()
  })

  it('compares as the route can: the one that waits with the one shown, the one shown with the one before it', () => {
    expect(rows.map((row) => compareFor(row, rows))).toEqual(['waiting', 'previous', null, null])
    const onlyOne = historyOf({ versions: [{ ...rows[1] }] })
    expect(compareFor(onlyOne[0], onlyOne)).toBeNull()
  })
})
