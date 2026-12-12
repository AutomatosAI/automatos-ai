/**
 * PRD-300, the "Tell Auto" bar (A5) — the example chips, built in the browser: an attached tile's common changes for
 * its kind; with none attached, an idea for each connected app the dashboard does not read yet, then one for each kind
 * of tile it holds, at most four; for a new dashboard, ideas from the connected apps.
 */
import { describe, expect, it } from 'vitest'

import { WORKED_DOCUMENT } from '@/lib/dashboards/__tests__/fixtures'
import { DESCRIBE_EXAMPLE } from '@/lib/dashboards/labels'
import {
  IDEAS_FROM_APPS,
  IDEAS_FROM_DASHBOARD,
  KIND_IDEAS,
  TILE_IDEAS,
  ideaFromApp,
  ideasForTile,
  newIdeaFromApp,
} from '@/lib/dashboards/labels-tell-auto'

import { appsRead, exampleChips, type ConnectedApp } from '../example-chips'

const APPS: readonly ConnectedApp[] = [
  { app: 'SHOP', label: 'Shop' },
  { app: 'MAIL', label: 'Mail' },
]

describe('the example chips', () => {
  it('reads which apps the dashboard reads', () => {
    expect(appsRead(WORKED_DOCUMENT)).toEqual(new Set(['SHOP']))
  })

  it('offers the dashboard’s ideas: the apps it does not read yet, then its kinds of tile', () => {
    expect(exampleChips(WORKED_DOCUMENT, [], APPS)).toEqual({
      label: IDEAS_FROM_DASHBOARD,
      sentences: [ideaFromApp('Mail'), KIND_IDEAS.Stat, KIND_IDEAS.Chart, KIND_IDEAS.Table],
    })
  })

  it('keeps to four', () => {
    const many = ['A', 'B', 'C', 'D', 'E'].map((key) => ({ app: key, label: key }))
    expect(exampleChips(WORKED_DOCUMENT, [], many).sentences).toHaveLength(4)
  })

  it('offers the last attached tile’s changes for its kind, named by its label', () => {
    expect(exampleChips(WORKED_DOCUMENT, ['latest', 'tasks_chart'], APPS)).toEqual({
      label: ideasForTile('Tasks by status'),
      sentences: TILE_IDEAS.Chart,
    })
  })

  it('falls back to the dashboard’s ideas for an attached part that is not a tile', () => {
    expect(exampleChips(WORKED_DOCUMENT, ['figures'], APPS).label).toBe(IDEAS_FROM_DASHBOARD)
  })

  it('offers a new dashboard ideas from the connected apps', () => {
    expect(exampleChips(null, [], APPS)).toEqual({
      label: IDEAS_FROM_APPS,
      sentences: [DESCRIBE_EXAMPLE, newIdeaFromApp('Shop'), newIdeaFromApp('Mail')],
    })
  })
})
