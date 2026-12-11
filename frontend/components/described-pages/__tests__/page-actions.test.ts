/**
 * PRD-300 §5.2 (US-221): what the page's host does with an action a Button raised. It acts on the four event names
 * only, and says one sentence for any other. Every address is built from the module's own pages, the record the
 * address names and the server's answer of what each button opens, never from text in the message; an action asks
 * first, titled by the button's own label.
 */
import { describe, expect, it, vi } from 'vitest'

// The host's own module reaches the api client and the workspace through its hooks; only its pure decision is
// tested here, so they are stood in for.
vi.mock('@/lib/api-client', () => ({ apiClient: {} }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: { id: 'ws-1' } }) }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

import type { PageAction } from '@/lib/a2ui/page-action'
import { pagesById } from '@/lib/described-pages/address'
import {
  ACTION_NEEDS_RECORD,
  ACTION_NOT_NOW,
  NOTHING_TO_OPEN,
  UNKNOWN_BUTTON_EVENT,
  UNREADABLE_RECORDS,
  unknownActionSentence,
  unknownPageSentence,
} from '@/lib/described-pages/labels'
import {
  EXAMPLE_DOCUMENT,
  RECORDS,
  RECORD_ONE,
  documentOf,
  recordsWith,
  rowWithDescribedPages,
} from '@/lib/described-pages/__tests__/page-fixtures'

import { hasTargetButtons, stepFor, type StepFacts } from '../page-actions'

const ROOM_ID = '7d1c2a4e-5b6f-4a8c-9d0e-1f2a3b4c5d6e'
const MESSAGE = documentOf(
  { id: 'close', component: 'Button', label: 'Close incident', action: { event: { name: 'record_action', context: { action: 'close' } } } },
  { id: 'to_room', component: 'Button', label: 'Open the room', action: { event: { name: 'open_room', context: { field: 'room' } } } },
)

const FACTS: StepFacts = {
  message: MESSAGE,
  pages: pagesById(rowWithDescribedPages()),
  records: RECORDS,
  recordId: RECORD_ONE,
  opens: { to_room: { room: ROOM_ID }, to_ticket: { ticket: 42 } },
}

const raised = (name: string, context: Record<string, unknown>, sourceComponentId = 'go'): PageAction => ({
  name,
  context,
  sourceComponentId,
})

describe('the four events', () => {
  it('opens a page of the module by its id, keeping the record the address names', () => {
    expect(stepFor(raised('open_page', { page: 'new-incident' }), FACTS)).toEqual({
      kind: 'go',
      href: `/m/automatos/example/incidents/new?record=${RECORD_ONE}`,
    })
    expect(stepFor(raised('open_page', { page: 'incidents' }), { ...FACTS, recordId: null })).toEqual({
      kind: 'go',
      href: '/m/automatos/example/incidents',
    })
  })

  it('opens the room and the ticket the server says this button opens, only when it is that kind', () => {
    expect(stepFor(raised('open_room', { field: 'room' }, 'to_room'), FACTS)).toEqual({ kind: 'go', href: `/rooms?room=${ROOM_ID}` })
    expect(stepFor(raised('open_ticket', { field: 'ticket' }, 'to_ticket'), FACTS)).toEqual({
      kind: 'go',
      href: '/command-center/board?task_id=42',
    })
    expect(stepFor(raised('open_ticket', { field: 'room' }, 'to_room'), FACTS)).toEqual({ kind: 'say', sentence: NOTHING_TO_OPEN })
    expect(stepFor(raised('open_room', { field: 'room' }, 'elsewhere'), FACTS)).toEqual({ kind: 'say', sentence: NOTHING_TO_OPEN })
    expect(stepFor(raised('open_room', { field: 'room' }, 'to_room'), { ...FACTS, opens: undefined })).toEqual({
      kind: 'say',
      sentence: NOTHING_TO_OPEN,
    })
  })

  it('asks first for a record action, titled by the button’s label, on the record the address names', () => {
    expect(stepFor(raised('record_action', { action: 'close' }, 'close'), FACTS)).toEqual({
      kind: 'ask',
      asking: { action: RECORDS.actions[0], recordId: RECORD_ONE, title: 'Close incident' },
    })
  })

  it('says why a record action cannot run: no records answer, no such action, no record, or not now', () => {
    const close = raised('record_action', { action: 'close' }, 'close')
    expect(stepFor(close, { ...FACTS, records: null })).toEqual({ kind: 'say', sentence: UNREADABLE_RECORDS })
    expect(stepFor(raised('record_action', { action: 'reopen' }, 'close'), FACTS)).toEqual({
      kind: 'say',
      sentence: unknownActionSentence('reopen'),
    })
    expect(stepFor(close, { ...FACTS, recordId: null })).toEqual({ kind: 'say', sentence: ACTION_NEEDS_RECORD })
    expect(stepFor(close, { ...FACTS, records: recordsWith({ writable: false }) })).toEqual({ kind: 'say', sentence: ACTION_NOT_NOW })
    const refused = { ...RECORDS, actions: RECORDS.actions.map((action) => ({ ...action, can_run: false })) }
    expect(stepFor(close, { ...FACTS, records: refused })).toEqual({ kind: 'say', sentence: ACTION_NOT_NOW })
  })

  it('says so for a page the module does not have', () => {
    expect(stepFor(raised('open_page', { page: 'archive' }), FACTS)).toEqual({ kind: 'say', sentence: unknownPageSentence('archive') })
  })
})

describe('anything else', () => {
  it.each([
    ['an unknown event', raised('open_url', { url: 'https://example.com' })],
    ['a page given as an address', raised('open_page', { page: '/settings' })],
    ['a context with a second name', raised('record_action', { action: 'close', page: 'incident' })],
    ['an empty context', raised('open_room', {})],
  ])('says one sentence and does nothing for %s', (_label, action) => {
    expect(stepFor(action, FACTS)).toEqual({ kind: 'say', sentence: UNKNOWN_BUTTON_EVENT })
  })
})

describe('asking the server what buttons open', () => {
  it('asks only when a button of the page opens a room or a ticket', () => {
    expect(hasTargetButtons(MESSAGE)).toBe(true)
    expect(hasTargetButtons(EXAMPLE_DOCUMENT)).toBe(false)
  })
})
