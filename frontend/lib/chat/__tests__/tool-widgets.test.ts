/**
 * What a turn's `tool-data` frame puts on the canvas (lib/chat/tool-widgets.ts), read out of the Chat component:
 * one widget per result, in order, each marked with the conversation and the tool it came from.
 */
import { describe, expect, it } from 'vitest'

import type { DatabaseResult, DocumentReference } from '@/types'
import { MISSION_APPROVAL_TITLE, TOOL_APPROVAL_TITLE } from '../approvals'
import { documentWidget, widgetsFromToolData } from '../tool-widgets'

const CHAT = 'chat-1'
const DOC: DocumentReference = { id: 4, filename: 'plan.md', excerpt: 'The plan', similarity: 0.9 }
const ROWS = {
  database: 'sales', sql: 'select 1', row_count: 0, data: [{ region: 'North', total: 3 }], columns: [], execution_time_ms: 5,
} satisfies DatabaseResult

describe('widgetsFromToolData', () => {
  it('makes nothing of a frame with none of these parts', () => {
    expect(widgetsFromToolData({}, CHAT)).toEqual([])
    expect(widgetsFromToolData({ emails: [], documents: null }, CHAT)).toEqual([])
  })

  it('puts the asks first, then the results, each naming its conversation', () => {
    const widgets = widgetsFromToolData(
      {
        documents: [DOC],
        database_results: [ROWS],
        code_snippets: [{ language: '', code: 'x = 1', file_path: 'a.py' }],
        tool_approval: { grant_id: 0, action: 'platform_delete_agent' },
        mission_approval: { mission_id: 'm-1', tasks: [{ title: 'Draft' }] },
        generated_document: { filename: 'report.pdf' },
        terminal_output: { command: 'ls' },
      },
      CHAT,
    )
    expect(widgets.map((widget) => widget.type)).toEqual([
      'mission_approval', 'tool_approval', 'data', 'document', 'code', 'document', 'terminal',
    ])
    expect(widgets.map((widget) => widget.title).slice(0, 2)).toEqual([MISSION_APPROVAL_TITLE, TOOL_APPROVAL_TITLE])
    expect(widgets.every((widget) => widget.metadata.conversationId === CHAT && widget.state === 'ready')).toBe(true)
    expect(widgets[0].data).toMatchObject({ mission_id: 'm-1', goal: '', task_count: 1 })
    expect(widgets[2].data).toMatchObject({ columns: ['region', 'total'], rowCount: 1 })
    expect(widgets[4].data).toMatchObject({ language: 'python' })
  })

  it('reads an email address with a name, a bare one and an object', () => {
    const [widget] = widgetsFromToolData(
      { emails: [{ id: 'e1', from: 'Ada Example <ada@example.com>', to: ['bo@example.com', { email: 'cy@example.com', name: 'Cy' }], body: 'Hello' }] },
      CHAT,
    )
    expect(widget.title).toBe('Emails (1)')
    expect(widget.data).toMatchObject({
      mode: 'list',
      emails: [{
        id: 'e1', subject: '(No Subject)', snippet: 'Hello', isRead: true, hasAttachments: false,
        from: { name: 'Ada Example', email: 'ada@example.com' },
        to: [{ email: 'bo@example.com' }, { name: 'Cy', email: 'cy@example.com' }],
      }],
    })
  })

  it('cuts a long command in the title and keeps it whole in the widget', () => {
    const command = 'a'.repeat(40)
    const [widget] = widgetsFromToolData({ terminal_output: { command } }, CHAT)
    expect(widget.title).toBe(`$ ${'a'.repeat(30)}...`)
    expect(widget.data).toMatchObject({ command, exitCode: 0 })
  })
})

describe('documentWidget', () => {
  it('takes the fullest text it was given', () => {
    expect(documentWidget(DOC, CHAT).data).toMatchObject({ content: 'The plan', hasFullContent: false })
    expect(documentWidget({ ...DOC, full_content: 'All of it', has_full_content: true }, CHAT).data)
      .toMatchObject({ content: 'All of it', hasFullContent: true })
  })
})
