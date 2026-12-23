import { describe, expect, it } from 'vitest'

import { parseChatLine } from '@/lib/chat/turn-frames'
import { toMessageViews } from '@/lib/rooms/message-view'
import { withPending } from '@/lib/rooms/pending'
import { foldRoomFrame, type RoomTurn } from '@/lib/rooms/post-message'
import { stripMarkdown } from '@/lib/strip-markdown'

describe('PRD-296 W4 — room stream traceability & approvals', () => {
  it('parses reasoning, progress, retracted narration, receipts, and tool-data approval frames', () => {
    expect(parseChatLine('d:{"type":"reasoning","data":{"delta":"Checking tests..."}}')).toEqual({
      kind: 'reasoning',
      delta: 'Checking tests...',
    })
    expect(parseChatLine('d:{"type":"progress","data":{"text":"Running pytest"}}')).toEqual({
      kind: 'progress',
      text: 'Running pytest',
    })
    expect(parseChatLine('d:{"type":"narration","data":{"text":"Claimed done","retracted":true}}')).toEqual({
      kind: 'narration',
      text: 'Claimed done',
      retracted: true,
    })
    const approvalFrame = parseChatLine(
      'd:{"type":"tool-data","data":{"tool_approval":{"grant_id":42,"action":"sandbox_create"}}}',
    )
    expect(approvalFrame?.kind).toBe('tool-data')
  })

  it('folds reasoning, non-retracted narration into progress, receipts, and approvals without dropping them', () => {
    let state = { turns: [] as readonly RoomTurn[], error: null as string | null }
    state = foldRoomFrame(state, { kind: 'room-turn', agentId: 31, agentName: 'Engineer', replyTo: 'm-1' })
    state = foldRoomFrame(state, { kind: 'reasoning', delta: 'Step 1: inspect discount.py. ' })
    state = foldRoomFrame(state, { kind: 'text', text: 'Let me check the repo.' })
    state = foldRoomFrame(state, { kind: 'narration', text: 'Let me check the repo.' })
    state = foldRoomFrame(state, { kind: 'progress', text: 'Running pytest in sandbox' })
    state = foldRoomFrame(state, {
      kind: 'tool-data',
      data: {
        receipts: {
          receipts: [{ action: 'sandbox_exec', kind: 'read', subject: 'pytest', effect: 'passed', status: 'done', link: null }],
        },
        tool_approval: { grant_id: 99, action: 'sandbox_create', message: 'Spin up container' },
      },
    })
    state = foldRoomFrame(state, { kind: 'text', text: 'Fixed the 1-cent bug.' })

    const turn = state.turns[0]
    expect(turn.text).toBe('Fixed the 1-cent bug.')
    expect(turn.reasoning).toBe('Step 1: inspect discount.py. ')
    expect(turn.progress).toEqual(['Let me check the repo.', 'Running pytest in sandbox'])
    expect(turn.receipts).toHaveLength(1)
    expect(turn.approvals).toHaveLength(1)
    expect(turn.approvals?.[0].key).toBe('tool-99')

    const views = toMessageViews(
      withPending({ saved: [], own: null, turns: state.turns, me: 1, myName: 'Alex' }),
      1,
    )
    expect(views[0].reasoning).toBe('Step 1: inspect discount.py. ')
    expect(views[0].narration).toEqual(['Let me check the repo.', 'Running pytest in sandbox'])
    expect(views[0].receipts).toHaveLength(1)
  })

  it('drops retracted narration without adding it to progress', () => {
    let state = { turns: [] as readonly RoomTurn[], error: null as string | null }
    state = foldRoomFrame(state, { kind: 'room-turn', agentId: 31, agentName: 'Engineer', replyTo: 'm-1' })
    state = foldRoomFrame(state, { kind: 'text', text: 'All fixed!' })
    state = foldRoomFrame(state, { kind: 'narration', text: 'All fixed!', retracted: true })
    expect(state.turns[0].text).toBe('')
    expect(state.turns[0].progress).toBeUndefined()
  })

  it('strips raw markdown syntax cleanly while preserving snake_case identifiers', () => {
    expect(stripMarkdown('## **TASK-101** fixed in `discount.py` via `sandbox_create` — see [PR #1](https://example.com)')).toBe(
      'TASK-101 fixed in discount.py via sandbox_create — see PR #1',
    )
    expect(stripMarkdown('Commit SHA: `7ae4873')).toBe('Commit SHA: 7ae4873')
  })
})
