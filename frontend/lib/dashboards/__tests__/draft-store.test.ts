/**
 * PRD-300 US-209 — a draft kept between two screens, for one workspace at a time.
 */
import { afterEach, describe, expect, it } from 'vitest'

import { heldDraftFor, useDraftStore } from '../draft-store'
import { WORKED_DOCUMENT } from './fixtures'

const DRAFT = { title: 'Orders', described_as: 'Orders this week.', document: WORKED_DOCUMENT, dashboard_id: null }

afterEach(() => {
  useDraftStore.getState().clear()
})

describe('the draft store', () => {
  it('holds one draft and gives it back for its workspace only', () => {
    useDraftStore.getState().hold({ workspaceId: 'ws-1', draft: DRAFT, chatId: 'chat-1' })
    const held = useDraftStore.getState().held
    expect(heldDraftFor(held, 'ws-1')?.draft).toEqual(DRAFT)
    expect(heldDraftFor(held, 'ws-2')).toBeNull()
    expect(heldDraftFor(held, undefined)).toBeNull()
  })

  it('replaces the draft held before, and drops it when cleared', () => {
    useDraftStore.getState().hold({ workspaceId: 'ws-1', draft: DRAFT, chatId: null })
    useDraftStore.getState().hold({ workspaceId: 'ws-1', draft: { ...DRAFT, title: 'Second' }, chatId: null })
    expect(useDraftStore.getState().held?.draft.title).toBe('Second')
    useDraftStore.getState().clear()
    expect(useDraftStore.getState().held).toBeNull()
  })
})
