/**
 * PRD-289 Wave 1 (US-108, D4) — the room composer: `@` offers the room's members (agents only to someone who may run
 * them, never the person typing), the arrows and Enter pick, Escape closes, the name is written and the member is
 * recorded, and what is sent beside the text is the members whose names are still in it. Enter sends, Shift+Enter
 * does not; a failed send puts the draft back and shows the sentence; Stop asks for the reply to be cancelled.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import React from 'react'

const toastError = vi.hoisted(() => vi.fn())
vi.mock('sonner', () => ({ toast: { error: toastError } }))

import {
  COMPOSER_LABEL,
  SILENT_MESSAGE_HINT,
  RoomComposer,
  type ReplyTarget,
  type RoomComposerProps,
} from '../room-composer'
import type { RoomCandidate } from '@/lib/rooms/types'

const MEMBERS: readonly RoomCandidate[] = [
  { type: 'user', id: 1, name: 'Ana' },
  { type: 'user', id: 2, name: 'Ben' },
  { type: 'agent', id: 7, name: 'Auto' },
]
const SELF = { type: 'user', id: 1 } as const

afterEach(() => {
  cleanup()
  toastError.mockClear()
})

function setup(over: Partial<RoomComposerProps> = {}) {
  const onSend = vi.fn(async () => ({ sent: true, error: null }))
  const onStop = vi.fn(async () => null)
  render(<RoomComposer members={MEMBERS} allowAgents self={SELF} sending={false} canStop onSend={onSend} onStop={onStop} {...over} />)
  const box = screen.getByLabelText(COMPOSER_LABEL) as HTMLTextAreaElement
  const type = (text: string) => fireEvent.change(box, { target: { value: text } })
  const key = (name: string, extra: Record<string, unknown> = {}) => fireEvent.keyDown(box, { key: name, ...extra })
  return { onSend, onStop, box, type, key }
}

function optionNames(): string[] {
  return screen.queryAllByRole('option').map((option) => option.textContent ?? '')
}

describe('RoomComposer — the @ list', () => {
  it('offers the members, never the person typing, and agents only when allowed', () => {
    const { type } = setup()
    type('@')
    expect(optionNames()).toEqual(['BenPerson', 'AutoAgent'])
    cleanup()
    const second = setup({ allowAgents: false })
    second.type('@')
    expect(optionNames()).toEqual(['BenPerson'])
  })

  it('moves with the arrows, picks with Enter, writes the name and sends the member', async () => {
    const { type, key, box, onSend } = setup()
    type('@')
    key('ArrowDown')
    expect(screen.getAllByRole('option')[1]).toHaveAttribute('aria-selected', 'true')
    key('Enter')
    expect(box.value).toBe('@Auto ')
    expect(screen.queryByRole('listbox')).toBeNull()
    expect(onSend).not.toHaveBeenCalled()
    type('@Auto what changed?')
    key('Enter')
    await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1))
    expect(onSend).toHaveBeenCalledWith({ text: '@Auto what changed?', mentions: [{ type: 'agent', id: 7 }] })
    await waitFor(() => expect(box.value).toBe(''))
  })

  it('drops a member whose name is no longer in the text', async () => {
    const { type, key, onSend } = setup()
    type('@B')
    key('Enter')
    type('hello')
    key('Enter')
    await waitFor(() => expect(onSend).toHaveBeenCalledWith({ text: 'hello', mentions: [] }))
  })

  it('closes with Escape without sending', () => {
    const { type, key, onSend } = setup()
    type('@')
    expect(screen.getByRole('listbox')).toBeTruthy()
    key('Escape')
    expect(screen.queryByRole('listbox')).toBeNull()
    expect(onSend).not.toHaveBeenCalled()
  })
})

describe('RoomComposer — sending', () => {
  it('sends on Enter and not on Shift+Enter', async () => {
    const { type, key, onSend } = setup()
    type('one line')
    key('Enter', { shiftKey: true })
    expect(onSend).not.toHaveBeenCalled()
    key('Enter')
    await waitFor(() => expect(onSend).toHaveBeenCalledWith({ text: 'one line', mentions: [] }))
  })

  it('puts the draft back and shows the sentence when the send is refused', async () => {
    const onSend = vi.fn(async () => ({ sent: false, error: 'Only the room’s members can write in it.' }))
    const { type, key, box } = setup({ onSend })
    type('hello')
    key('Enter')
    await waitFor(() => expect(toastError).toHaveBeenCalledWith('Only the room’s members can write in it.'))
    expect(box.value).toBe('hello')
  })

  it('offers Stop while a reply is written, and asks for the cancel', async () => {
    const { onStop } = setup({ sending: true })
    expect(screen.queryByRole('button', { name: 'Send' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Stop the reply' }))
    await waitFor(() => expect(onStop).toHaveBeenCalledTimes(1))
  })

  it('shows Stop disabled, not hidden, until the saved message is known', () => {
    const { onStop } = setup({ sending: true, canStop: false })
    const button = screen.getByRole('button', { name: 'Stop the reply' })
    expect(button).toBeDisabled()
    fireEvent.click(button)
    expect(onStop).not.toHaveBeenCalled()
  })

  it('shows the server sentence when Stop is refused', async () => {
    const onStop = vi.fn(async () => 'Only the author or the room’s owner can stop this.')
    setup({ sending: true, onStop })
    fireEvent.click(screen.getByRole('button', { name: 'Stop the reply' }))
    await waitFor(() => expect(toastError).toHaveBeenCalledWith('Only the author or the room’s owner can stop this.'))
    expect(onStop).toHaveBeenCalledTimes(1)
  })
})

describe('RoomComposer — reply banner, quick-mention pills, and silent cue', () => {
  const TARGET: ReplyTarget = { id: 'msg-1', authorName: 'Auto', preview: 'Should I pull the last 50 logs?' }

  it('shows a dismissible reply banner, passes replyTo on send, and restores replyTarget on failure', async () => {
    const onCancelReply = vi.fn()
    const onRestoreReply = vi.fn()
    const onSend = vi.fn(async () => ({ sent: false, error: 'Network error' }))
    const { type, key, box } = setup({ replyTarget: TARGET, onCancelReply, onRestoreReply, onSend })

    expect(screen.getByTestId('room-reply-banner')).toHaveTextContent('Replying to Auto: Should I pull the last 50 logs?')
    fireEvent.click(screen.getByRole('button', { name: 'Dismiss reply' }))
    expect(onCancelReply).toHaveBeenCalledTimes(1)

    onCancelReply.mockClear()
    type('Yes please')
    key('Enter')
    await waitFor(() =>
      expect(onSend).toHaveBeenCalledWith({ text: 'Yes please', mentions: [], replyTo: 'msg-1' }),
    )
    expect(onCancelReply).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(box.value).toBe('Yes please'))
    // Banner stayed mounted in this controlled test, so check restoration when banner was cleared.
    cleanup()
    const restoreSpy = vi.fn()
    function Controlled() {
      const [reply, setReply] = React.useState<ReplyTarget | null>(TARGET)
      return (
        <RoomComposer
          members={MEMBERS}
          allowAgents
          self={SELF}
          sending={false}
          canStop
          replyTarget={reply}
          onCancelReply={() => setReply(null)}
          onRestoreReply={(restored) => {
            restoreSpy(restored)
            setReply(restored)
          }}
          onSend={async () => ({ sent: false, error: 'Refused' })}
          onStop={async () => null}
        />
      )
    }
    render(<Controlled />)
    const controlledBox = screen.getByLabelText(COMPOSER_LABEL) as HTMLTextAreaElement
    fireEvent.change(controlledBox, { target: { value: 'Try again' } })
    fireEvent.keyDown(controlledBox, { key: 'Enter' })
    await waitFor(() => expect(restoreSpy).toHaveBeenCalledWith(TARGET))
    expect(screen.getByTestId('room-reply-banner')).toBeTruthy()
    expect(controlledBox.value).toBe('Try again')
  })

  it('shows quick-mention pills and silent-message hint only when allowAgents and 1..5 eligible agents, hiding hint once mentioned', async () => {
    const { box, onSend, key } = setup()
    expect(screen.getByTestId('room-silent-hint')).toHaveTextContent(SILENT_MESSAGE_HINT)
    const pill = screen.getByRole('button', { name: '@Auto' })
    fireEvent.click(pill)
    expect(box.value).toBe('@Auto ')
    expect(screen.queryByTestId('room-silent-hint')).toBeNull()
    expect(pill).toHaveAttribute('aria-pressed', 'true')
    key('Enter')
    await waitFor(() => expect(onSend).toHaveBeenCalledWith({ text: '@Auto', mentions: [{ type: 'agent', id: 7 }] }))
  })

  it('hides quick-mention pills and silent-message hint when allowAgents is false or there are no eligible agents', () => {
    setup({ allowAgents: false })
    expect(screen.queryByTestId('room-quick-mentions')).toBeNull()
    expect(screen.queryByTestId('room-silent-hint')).toBeNull()

    cleanup()
    setup({ members: MEMBERS.filter((member) => member.type !== 'agent') })
    expect(screen.queryByTestId('room-quick-mentions')).toBeNull()
    expect(screen.queryByTestId('room-silent-hint')).toBeNull()
  })

  it('hides quick-mention pills when more than 5 eligible agents exist while keeping the silent-message hint', () => {
    const sixAgents: RoomCandidate[] = Array.from({ length: 6 }, (_, i) => ({
      type: 'agent',
      id: 10 + i,
      name: `Agent${i}`,
    }))
    setup({ members: sixAgents })
    expect(screen.queryByTestId('room-quick-mentions')).toBeNull()
    expect(screen.getByTestId('room-silent-hint')).toBeTruthy()
  })
})
