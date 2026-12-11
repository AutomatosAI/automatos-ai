/**
 * PRD-300 US-213 — a dashboard draft on a chat turn's `tool-data` frame goes on the reply being streamed, stamped with
 * the workspace it was made in, so the reply can offer it as a card there. Another frame, or a draft that cannot be
 * read, sets nothing; nothing read is changed.
 */
import { describe, expect, it } from 'vitest'

import { DASHBOARD_ID, WORKED_DOCUMENT } from '@/lib/dashboards/__tests__/fixtures'
import type { ChatMessage } from '@/types'

import { liveDashboardDraftFromToolData, withDashboardDraftOnTheReply } from '../dashboard-draft'

const DRAFT = { title: 'Orders this week', described_as: 'Orders this week', document: WORKED_DOCUMENT, dashboard_id: DASHBOARD_ID }

function message(id: string, role: 'user' | 'assistant'): ChatMessage {
  return { id, role, content: '', parts: [] } as unknown as ChatMessage
}

describe('the draft on a tool-data frame', () => {
  it('is read from the frame Auto’s draft tool fills', () => {
    expect(liveDashboardDraftFromToolData({ type: 'tool-data', data: { dashboard_draft: DRAFT } })).toEqual(DRAFT)
  })

  it('is nothing for another frame, or for a draft that cannot be read', () => {
    expect(liveDashboardDraftFromToolData({ type: 'receipts', data: { dashboard_draft: DRAFT } })).toBeUndefined()
    expect(liveDashboardDraftFromToolData({ type: 'tool-data', data: { other: 1 } })).toBeUndefined()
    expect(liveDashboardDraftFromToolData({ type: 'tool-data', data: { dashboard_draft: { ...DRAFT, document: {} } } })).toBeUndefined()
  })

  it('goes on the last reply only, stamped with the workspace it was made in, and the list read is not changed', () => {
    const messages = [message('a', 'assistant'), message('b', 'user'), message('c', 'assistant'), message('d', 'user')]
    const after = withDashboardDraftOnTheReply(messages, DRAFT, 'ws-1')
    expect(after[2].dashboardDraft).toEqual({ ...DRAFT, workspaceId: 'ws-1' })
    expect(after[0].dashboardDraft).toBeUndefined()
    expect(messages[2].dashboardDraft).toBeUndefined()
    expect(withDashboardDraftOnTheReply([message('b', 'user')], DRAFT, 'ws-1')).toHaveLength(1)
  })
})
