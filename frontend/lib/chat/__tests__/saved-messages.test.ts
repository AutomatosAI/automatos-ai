/**
 * The conversation on screen beside the server's saved copy (lib/chat/saved-messages.ts): a message sent on this page
 * is recognised in the saved list, though the two copies have different ids, and only what the screen lacks is added.
 */
import { describe, expect, it } from 'vitest'

import { newestTurnIsAnswered, withMissingSaved } from '@/lib/chat/saved-messages'
import type { ChatMessage } from '@/types'

/** A message as useChat keeps it. */
const live = (id: string, role: 'user' | 'assistant', text: string, more: object = {}) =>
  ({ id, role, content: text, parts: [{ type: 'text', text }], ...more }) as unknown as ChatMessage

/** A row as getChatMessages hands it over: a part has every field the backend knows, the unused ones null. */
const row = (id: string, role: 'user' | 'assistant', text: string, source: object | null = null) =>
  ({ id, role, parts: [{ type: 'text', text, filename: null, url: null, attachment_id: null }], source }) as unknown as ChatMessage

const BACKGROUND = { origin: 'watcher', label: 'Auto · background' }
const NOTE = { origin: 'turn_error', label: 'Error', code: 'turn_failed' }
const STOPPED = { origin: 'turn_error', label: 'Error', code: 'turn_stopped' }
const VOICE = { origin: 'voice', label: 'Voice' }
const ids = (messages: readonly ChatMessage[]) => messages.map((message) => message.id)

describe('withMissingSaved', () => {
  it('adds only the background message below turns sent on this page', () => {
    const shown = [live('u-live', 'user', 'Hello'), live('r1', 'assistant', 'Hi.'), live('u2-live', 'user', 'Bye'), live('r2', 'assistant', 'Bye.')]
    const saved = [
      row('u1', 'user', 'Hello'), row('r1', 'assistant', 'Hi.'), row('u2', 'user', 'Bye'), row('r2', 'assistant', 'Bye.'),
      row('b1', 'assistant', 'The run finished.', BACKGROUND),
    ]
    const merged = withMissingSaved(shown, saved)
    expect(ids(merged)).toEqual(['u-live', 'r1', 'u2-live', 'r2', 'b1'])
    expect(withMissingSaved(merged, saved)).toBe(merged)
  })

  it('puts a message that lands while a reply is being written above that reply, where it was saved', () => {
    const shown = [live('u-live', 'user', 'Hello'), live('r1', 'assistant', 'Hi th')]
    const saved = [row('u1', 'user', 'Hello'), row('b1', 'assistant', 'The run finished.', BACKGROUND)]
    expect(ids(withMissingSaved(shown, saved))).toEqual(['u-live', 'b1', 'r1'])
  })

  it('tells the same words sent twice apart, and leaves out the turn Regenerate replaced', () => {
    const twice = [live('a-live', 'user', 'Go on'), live('r1', 'assistant', 'One.'), live('b-live', 'user', 'Go on'), live('r2', 'assistant', 'Two.')]
    const saved = [
      row('a', 'user', 'Go on'), row('r1', 'assistant', 'One.'), row('b', 'user', 'Go on'), row('r2', 'assistant', 'Two.'),
      row('b1', 'assistant', 'Done.', BACKGROUND),
    ]
    expect(ids(withMissingSaved(twice, saved))).toEqual(['a-live', 'r1', 'b-live', 'r2', 'b1'])
    const again = [live('b-live', 'user', 'Go on', { askedAgain: 1 }), live('r2', 'assistant', 'Two.')]
    expect(ids(withMissingSaved(again, saved))).toEqual(['b-live', 'r2', 'b1'])
  })

  it('adds a turn with the same words from another device, however often this screen asked its own again', () => {
    const elsewhere = [row('e', 'user', 'Yes'), row('re', 'assistant', 'Booked.')]
    const here = ['1', '2', '3'].flatMap((at) => [row(`u${at}`, 'user', 'Yes'), row(`r${at}`, 'assistant', `Try ${at}.`)])
    const sentOnce = [live('u-live', 'user', 'Yes'), live('r1', 'assistant', 'Try 1.')]
    expect(ids(withMissingSaved(sentOnce, [...elsewhere, ...here.slice(0, 2)]))).toEqual(['e', 're', 'u-live', 'r1'])
    const askedTwiceMore = [live('u-live', 'user', 'Yes', { askedAgain: 2 }), live('r3', 'assistant', 'Try 3.')]
    expect(ids(withMissingSaved(askedTwiceMore, [...elsewhere, ...here]))).toEqual(['e', 're', 'u-live', 'r3'])
  })

  it("adds a message with this page's words when it is another one, sent from elsewhere", () => {
    const shown = [live('u-live', 'user', 'Hello'), live('r1', 'assistant', 'Hi.')]
    const saved = [row('u1', 'user', 'Hello'), row('r1', 'assistant', 'Hi.'), row('u2', 'user', 'Hello'), row('r2', 'assistant', 'Hi again.')]
    const merged = withMissingSaved(shown, saved)
    expect(merged).toHaveLength(4)
    expect(ids(merged)).toEqual(['u-live', 'r1', 'u2', 'r2'])
  })

  it('knows a message by its attachments, not by its words alone', () => {
    const file = (attachmentId: string) => ({ type: 'file', filename: 'a.pdf', attachment_id: attachmentId })
    const sent = { ...live('u-live', 'user', ''), parts: [file('att-2'), { type: 'text', text: '' }] } as unknown as ChatMessage
    const other = { ...row('u1', 'user', ''), parts: [{ ...file('att-1'), text: null }, { type: 'text', text: '' }] } as unknown as ChatMessage
    const same = { ...row('u2', 'user', ''), parts: [{ ...file('att-2'), text: null }, { type: 'text', text: '' }] } as unknown as ChatMessage
    expect(ids(withMissingSaved([sent], [same, other]))).toEqual(['u-live', 'u1'])
  })

  it('leaves out the note of a turn that failed on screen, and adds what came after it below the failed reply', () => {
    const failed = live('r-live', 'assistant', '', { error: { message: 'It stopped.', code: null } })
    const saved = [row('u1', 'user', 'Hello'), row('n1', 'assistant', '⚠️ It stopped.', NOTE), row('b1', 'assistant', 'Done.', BACKGROUND)]
    expect(ids(withMissingSaved([live('u-live', 'user', 'Hello'), failed], saved))).toEqual(['u-live', 'r-live', 'b1'])
  })

  it('leaves out the note of a step that failed after the reply was saved, when that reply shows the failure', () => {
    const shown = [live('u-live', 'user', 'Hello'), live('r1', 'assistant', 'Hi.', { error: { message: 'It stopped.', code: null } })]
    const saved = [row('u1', 'user', 'Hello'), row('r1', 'assistant', 'Hi.'), row('n1', 'assistant', '⚠️ It stopped.', NOTE)]
    expect(withMissingSaved(shown, saved)).toBe(shown)
  })

  it('adds the note of a turn whose failure the screen never showed', () => {
    const lostReply = [live('u-live', 'user', 'Hello')]
    const saved = [row('u1', 'user', 'Hello'), row('n1', 'assistant', '⚠️ It stopped.', NOTE)]
    expect(ids(withMissingSaved(lostReply, saved))).toEqual(['u-live', 'n1'])

    const failedHere = [...lostReply, live('r-live', 'assistant', '', { error: { message: 'It stopped.', code: null } })]
    const elsewhere = [...saved, row('u2', 'user', 'And now?'), row('n2', 'assistant', '⚠️ It stopped.', STOPPED)]
    expect(ids(withMissingSaved(failedHere, elsewhere))).toEqual(['u-live', 'r-live', 'u2', 'n2'])
  })

  it('leaves out the note of a turn stopped on this page', () => {
    const shown = [live('u-live', 'user', 'Hello')]
    const saved = [row('u1', 'user', 'Hello'), row('n1', 'assistant', '⚠️ This reply was stopped.', STOPPED)]
    expect(withMissingSaved(shown, saved)).toBe(shown)
  })

  it('leaves out a spoken turn and a failed one that Regenerate replaced', () => {
    const shown = [live('u-live', 'user', 'Hello', { askedAgain: 1 }), live('r2', 'assistant', 'Hi again.')]
    const again = [row('u2', 'user', 'Hello'), row('r2', 'assistant', 'Hi again.')]
    const spoken = [row('v1', 'user', 'Hello', VOICE), row('r1', 'assistant', 'Hi.', VOICE), ...again]
    const failed = [row('u1', 'user', 'Hello'), row('n1', 'assistant', '⚠️ It stopped.', NOTE), ...again]
    expect(withMissingSaved(shown, spoken)).toBe(shown)
    expect(withMissingSaved(shown, failed)).toBe(shown)
  })

  it('puts a turn from elsewhere, typed or spoken, above the newer one sent on this page', () => {
    const shown = [live('u-live', 'user', 'Hello'), live('r2', 'assistant', 'Hi.')]
    for (const source of [null, VOICE]) {
      const saved = [
        row('u1', 'user', 'What is on today?', source), row('r1', 'assistant', 'Two meetings.', source),
        row('u2', 'user', 'Hello'), row('r2', 'assistant', 'Hi.'),
      ]
      expect(ids(withMissingSaved(shown, saved))).toEqual(['u1', 'r1', 'u-live', 'r2'])
    }
  })
})

describe('newestTurnIsAnswered', () => {
  const asked = [row('u1', 'user', 'Hello'), row('r1', 'assistant', 'Hi.'), row('u2', 'user', 'And now?')]

  it('is so with a reply or a failure note after the newest message, and not with a background message alone', () => {
    expect(newestTurnIsAnswered(asked)).toBe(false)
    expect(newestTurnIsAnswered([...asked, row('b1', 'assistant', 'Done.', BACKGROUND)])).toBe(false)
    expect(newestTurnIsAnswered([...asked, row('b1', 'assistant', 'Done.', BACKGROUND), row('r2', 'assistant', 'Now.')])).toBe(true)
    expect(newestTurnIsAnswered([...asked, row('n1', 'assistant', '⚠️ It stopped.', NOTE)])).toBe(true)
  })
})
