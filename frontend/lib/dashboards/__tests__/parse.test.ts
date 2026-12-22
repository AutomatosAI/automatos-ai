/**
 * PRD-300 US-209 — every answer of the dashboard routes is read by its parser, and an unknown status or a missing
 * field refuses the whole answer.
 */
import { describe, expect, it } from 'vitest'

import {
  parseDashboardAnswer,
  parseDashboardChange,
  parseDashboardData,
  parseDashboardDraft,
  parseDashboardList,
  parseDeleted,
  parseDraftAnswer,
  parsePageMessage,
  parseRefresh,
  parseStarters,
} from '../parse'
import {
  BY_WIDTH_DOCUMENT,
  CATALOG_ID,
  DASHBOARD_ID,
  RECORD,
  SHOWN_VERSION,
  SURFACE_ID,
  WORKED_DOCUMENT,
  changeAnswer,
  dataMessage,
  orderState,
  readAnswer,
  readMessage,
} from './fixtures'

describe('parsePageMessage', () => {
  it('reads the worked example as stored', () => {
    expect(parsePageMessage(WORKED_DOCUMENT)).toEqual(WORKED_DOCUMENT)
  })

  it('reads the worked example laid out by width, keeping each width (D23)', () => {
    expect(parsePageMessage(BY_WIDTH_DOCUMENT)).toEqual(BY_WIDTH_DOCUMENT)
  })

  it('refuses another catalogue, another version and a key a page does not have', () => {
    const surface = WORKED_DOCUMENT.createSurface
    expect(parsePageMessage({ ...WORKED_DOCUMENT, version: '0.9' })).toBeNull()
    expect(parsePageMessage({ version: '1.0', createSurface: { ...surface, catalogId: 'other' } })).toBeNull()
    expect(parsePageMessage({ version: '1.0', createSurface: { ...surface, theme: {} } })).toBeNull()
    expect(parsePageMessage({ ...WORKED_DOCUMENT, extra: 1 })).toBeNull()
  })

  it('refuses a component without an id and a feeds block that is not an object', () => {
    const surface = WORKED_DOCUMENT.createSurface
    const noId = { ...surface, components: [{ component: 'Stack', children: [] }] }
    expect(parsePageMessage({ version: '1.0', createSurface: noId })).toBeNull()
    const badFeeds = { ...surface, metadata: { extensions: { app_automatos_feeds: [] } } }
    expect(parsePageMessage({ version: '1.0', createSurface: badFeeds })).toBeNull()
  })

  it('never hands back the object it was given', () => {
    const parsed = parsePageMessage(WORKED_DOCUMENT)
    expect(parsed).not.toBe(WORKED_DOCUMENT)
    expect(Object.isFrozen(parsed)).toBe(true)
  })
})

describe('parseDashboardAnswer', () => {
  it('reads the read and its feeds from the message data model', () => {
    const answer = parseDashboardAnswer(readAnswer(42))
    expect(answer?.dashboard).toEqual(RECORD)
    expect(answer?.messages).toHaveLength(1)
    expect(answer?.feeds.orders).toEqual(orderState(42))
    expect(answer?.feeds.tasks.status).toBe('ok')
    expect(answer?.refreshed_at).toBe('2026-12-10T21:02:00Z')
  })

  it('reads a feed whose stored definition no longer passes its check, as the server sends it', () => {
    const refused = {
      status: 'failed',
      source: { kind: null, name: null },
      fetched_at: null,
      every: null,
      error: 'This source refreshes more often than this workspace allows.',
      data: null,
      took_ms: null,
      tried_at: null,
      describe: { asks: [], shows: "Nothing: this feed's definition does not pass its check." },
    }
    const message = readMessage(42)
    const withRefused = {
      ...message,
      createSurface: { ...message.createSurface, dataModel: { feeds: { orders: orderState(42), tasks: refused } } },
    }
    const answer = parseDashboardAnswer({ ...readAnswer(), messages: [withRefused] })
    expect(answer?.feeds.tasks.status).toBe('failed')
    expect(answer?.feeds.tasks.source).toEqual({ kind: 'unchecked' })
    expect(answer?.feeds.tasks.error).toBe(refused.error)
    expect(answer?.feeds.orders).toEqual(orderState(42))
    const data = parseDashboardData({
      messages: [{ ...dataMessage(42), updateDataModel: { ...dataMessage(42).updateDataModel, value: { tasks: refused } } }],
      refreshed_at: null,
    })
    expect(data?.feeds.tasks.source).toEqual({ kind: 'unchecked' })
    const halfNamed = { ...refused, source: { kind: null, name: 'List orders' } }
    const halfMessage = { ...message, createSurface: { ...message.createSurface, dataModel: { feeds: { tasks: halfNamed } } } }
    expect(parseDashboardAnswer({ ...readAnswer(), messages: [halfMessage] })).toBeNull()
  })

  it('reads the shown version’s id, the version a save names; none when the answer has none', () => {
    expect(parseDashboardAnswer(readAnswer())?.shown_version).toBe(SHOWN_VERSION)
    expect(parseDashboardAnswer({ ...readAnswer(), shown_version: null })?.shown_version).toBeNull()
    const { shown_version: _left, ...older } = readAnswer()
    expect(parseDashboardAnswer(older)?.shown_version).toBeNull()
  })

  it('reads a dashboard with no version shown: no messages and no feeds', () => {
    const answer = parseDashboardAnswer({ ...readAnswer(), messages: [], document: null, refreshed_at: null })
    expect(answer?.messages).toEqual([])
    expect(answer?.feeds).toEqual({})
    expect(answer?.document).toBeNull()
  })

  it('refuses an unknown feed status, a missing field and another catalogue', () => {
    const message = readMessage(42)
    const strange = {
      ...message,
      createSurface: { ...message.createSurface, dataModel: { feeds: { orders: { ...orderState(1), status: 'odd' } } } },
    }
    expect(parseDashboardAnswer({ ...readAnswer(), messages: [strange] })).toBeNull()
    const { can_change: _dropped, ...missing } = readAnswer()
    expect(parseDashboardAnswer(missing)).toBeNull()
    expect(parseDashboardAnswer({ ...readAnswer(), catalogue: 'other' })).toBeNull()
    expect(parseDashboardAnswer({ ...readAnswer(), dashboard: { ...RECORD, audience: 'everyone' } })).toBeNull()
  })

  it('requires the read fields a write does not carry', () => {
    expect(parseDashboardAnswer(changeAnswer())).toBeNull()
  })
})

describe('parseDashboardChange', () => {
  it('reads a write answer with a version that waits', () => {
    const waiting = { version: 'v2', by_you: true, created_at: '2026-12-10T10:00:00Z', note: null, saved_by_name: 'Ana' }
    const change = parseDashboardChange(changeAnswer({ needs_approval: true, waiting }))
    expect(change?.waiting).toEqual(waiting)
    expect(change?.needs_approval).toBe(true)
    expect(change?.catalogue).toBe(CATALOG_ID)
  })

  it('refuses a waiting version without its saver', () => {
    const waiting = { version: 'v2', by_you: true, created_at: '2026-12-10T10:00:00Z', note: null }
    expect(parseDashboardChange(changeAnswer({ waiting }))).toBeNull()
  })
})

describe('parseDashboardList', () => {
  it('reads the list and refuses it whole when one item is refused', () => {
    const item = { ...RECORD, shown: true, waiting: null, can_approve: false }
    expect(parseDashboardList({ dashboards: [item] })).toEqual([item])
    expect(parseDashboardList({ dashboards: [item, { ...item, shown: 'yes' }] })).toBeNull()
    expect(parseDashboardList({})).toBeNull()
  })
})

describe('parseDashboardData', () => {
  it('reads the feeds the message sets', () => {
    const data = parseDashboardData({ messages: [dataMessage(57)], refreshed_at: null })
    expect(data?.feeds.orders.data).toEqual(orderState(57).data)
  })

  it('refuses a message for another path', () => {
    const message = dataMessage(57)
    const elsewhere = { ...message, updateDataModel: { ...message.updateDataModel, path: '/other' } }
    expect(parseDashboardData({ messages: [elsewhere], refreshed_at: null })).toBeNull()
  })
})

describe('the smaller answers', () => {
  it('reads a refresh, a delete and the starters', () => {
    expect(parseRefresh({ dashboard: DASHBOARD_ID, feeds: ['orders'], next_tick_seconds: 30 })).toEqual({
      dashboard: DASHBOARD_ID, feeds: ['orders'], next_tick_seconds: 30,
    })
    expect(parseRefresh({ dashboard: DASHBOARD_ID, feeds: ['orders'] })).toBeNull()
    expect(parseDeleted({ deleted: DASHBOARD_ID, versions: 3 })).toEqual({ deleted: DASHBOARD_ID, versions: 3 })
    const starter = {
      key: 'shop_week', title: 'Shop this week', described_as: 'Orders.', ready: false, document: null,
      apps: [{ app: 'shopify', label: 'Shop', connected: false }],
    }
    expect(parseStarters({ starters: [starter] })).toEqual([starter])
    expect(parseStarters({ starters: [{ ...starter, apps: [{ app: 'shopify' }] }] })).toBeNull()
  })

  it('reads a draft answer with its one message', () => {
    const answer = parseDraftAnswer({ document: WORKED_DOCUMENT, messages: [readMessage(5)] })
    expect(answer?.feeds.orders).toEqual(orderState(5))
    expect(parseDraftAnswer({ document: WORKED_DOCUMENT, messages: [] })).toBeNull()
  })
})

describe('parseDashboardDraft', () => {
  const draft = { title: 'Orders', described_as: null, document: WORKED_DOCUMENT, dashboard_id: null }

  it('reads the draft beside whatever else the frame carries', () => {
    expect(parseDashboardDraft({ other: 1, dashboard_draft: draft })).toEqual(draft)
    expect(parseDashboardDraft({ dashboard_draft: { ...draft, base_version: 'v-2' } })?.base_version).toBe('v-2')
    expect(parseDashboardDraft({ dashboard_draft: { ...draft, base_version: '' } })).toEqual(draft)
    expect(parseDashboardDraft({ dashboard_draft: { ...draft, base_version: 7 } })).toEqual(draft)
    expect(parseDashboardDraft({ dashboard_draft: { ...draft, dashboard_id: DASHBOARD_ID } })?.dashboard_id).toBe(
      DASHBOARD_ID,
    )
  })

  it('answers null for a frame without one, or a malformed one', () => {
    expect(parseDashboardDraft({ other: 1 })).toBeNull()
    expect(parseDashboardDraft({ dashboard_draft: { ...draft, document: { surfaceId: SURFACE_ID } } })).toBeNull()
    expect(parseDashboardDraft(null)).toBeNull()
  })
})
