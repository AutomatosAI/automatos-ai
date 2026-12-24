/**
 * PRD-306 — the interview card: one question at a time, one answer or several, the person's own words up to 1,000
 * characters, a skip, and a submit that locks it and sends the answers on. Text is drawn as text. A 409 shows the
 * answers that were there first and sends nothing; a follow-up that could not go out is offered again.
 */
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { ChatMessage } from '@/types'

const api = vi.hoisted(() => ({ patch: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('../message', () => ({
  Message: ({ message }: { message: ChatMessage }) => <div data-testid="the-message">{message.id}</div>,
}))

import { REPLY_CHIP_EVENT } from '@/components/proactive/reply-chip-event'
import { ThreadGrillMe } from '@/components/proactive/thread-grill-me'
import { cardOf, LOCKED_PART, MESSAGE_ID, PART } from '@/lib/chat/__tests__/grill-me-fixtures'
import { useGrillMeStore } from '@/lib/chat/grill-me-store'
import { LEFT_TO_AUTO } from '../grill-me-answers'
import { GrillMeCard, SEND_AGAIN, SKIP_LABEL, SUBMIT_LABEL, type GrillMeCardProps } from '../grill-me-card'
import { OTHER_TEXT_LABEL } from '../grill-me-question'
import { MessageWithReceipts } from '../message-with-receipts'

const FOLLOW_UP = 'My answers to "Confirm rollout defaults": …'
const nameOf = (by: string) => (by === 'user:5' ? 'Rita' : 'Someone')

function show(part: unknown = PART, props: Partial<GrillMeCardProps> = {}) {
  const send = vi.fn(() => true as unknown)
  render(<GrillMeCard card={cardOf(part)} nameOf={nameOf} send={send} {...props} />)
  return send
}
const press = (name: string | RegExp) => fireEvent.click(screen.getByRole('button', { name }))
const pick = (role: 'radio' | 'checkbox', name: RegExp) => fireEvent.click(screen.getByRole(role, { name }))

function answerBoth() {
  pick('radio', /Hard stop/)
  press('Next')
  pick('checkbox', /Email/)
  pick('checkbox', /Chat/)
}

beforeEach(() => {
  api.patch.mockReset()
  api.patch.mockResolvedValue({ card: LOCKED_PART, follow_up: FOLLOW_UP, linked_writes: [], linked_write_skipped: null })
  useGrillMeStore.setState({ answered: {}, opened: {} })
})
afterEach(cleanup)

describe('filling it in', () => {
  it('asks one question at a time and goes back with the answer kept', () => {
    show()
    expect(screen.getByText('Question 1 of 2')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled()
    pick('radio', /Alert only/)
    press('Next')
    expect(screen.getByText('Question 2 of 2')).toBeTruthy()
    press('Back')
    expect(screen.getByRole('radio', { name: /Alert only/ })).toBeChecked()
  })

  it('keeps what was filled in when the chat draws the card anew', () => {
    show()
    pick('radio', /Alert only/)
    press('Next')
    pick('checkbox', /Email/)
    cleanup()
    show()
    expect(screen.getByRole('checkbox', { name: /Email/ })).toBeChecked()
    press('Back')
    expect(screen.getByRole('radio', { name: /Alert only/ })).toBeChecked()
  })

  it.each(['constructor', '__proto__'])('takes a question whose id is %s', (id) => {
    show({ ...PART, questions: [{ ...PART.questions[0], id }, PART.questions[1]] })
    expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled()
    pick('radio', /Hard stop/)
    expect(screen.getByRole('radio', { name: /Hard stop/ })).toBeChecked()
    expect(screen.getByRole('button', { name: 'Next' })).toBeEnabled()
  })

  it('marks the recommended option and chooses nothing for the person', () => {
    show()
    expect(screen.getByRole('radio', { name: /Hard stop.*Recommended.*Prevents runaway spend/ })).not.toBeChecked()
  })

  it('says before anything is chosen where the choices also go', () => {
    show({ ...PART, target_task_id: 42, target_task_label: '#0042 Rollout' })
    expect(screen.getByText(/also saved to the notes of #0042 Rollout, where the workspace can read them/)).toBeTruthy()
    cleanup()
    show()
    expect(screen.queryByText(/also saved to/)).toBeNull()
  })

  it('takes one answer where one is asked, and several where several are', () => {
    show()
    pick('radio', /Hard stop/)
    pick('radio', /Alert only/)
    expect(screen.getByRole('radio', { name: /Hard stop/ })).not.toBeChecked()
    press('Next')
    pick('checkbox', /Email/)
    pick('checkbox', /Chat/)
    expect(screen.getByRole('checkbox', { name: /Email/ })).toBeChecked()
    expect(screen.getByRole('checkbox', { name: /Chat/ })).toBeChecked()
  })

  it('counts the person’s own words and holds them to 1,000 characters', () => {
    show()
    pick('radio', /Other/)
    expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled()
    fireEvent.change(screen.getByLabelText(OTHER_TEXT_LABEL), { target: { value: 'x'.repeat(1200) } })
    expect(screen.getByLabelText<HTMLTextAreaElement>(OTHER_TEXT_LABEL).value).toHaveLength(1000)
    expect(screen.getByText('1000 / 1000')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Next' })).toBeEnabled()
  })
})

describe('submitting it', () => {
  it('sends only the answers, locks the card, then sends the follow-up once', async () => {
    const send = show()
    answerBoth()
    press(SUBMIT_LABEL)

    expect(await screen.findByTestId('grill-me-locked')).toHaveTextContent('Answered by Rita')
    expect(api.patch).toHaveBeenCalledWith(`/api/chat/messages/${MESSAGE_ID}/interviews/gm_0a1b2c3d`, {
      answers: [
        { question_id: 'overrun', selected_option_ids: ['hard_stop'], other_text: null, skipped: false },
        { question_id: 'channels', selected_option_ids: ['email', 'chat'], other_text: null, skipped: false },
      ],
    })
    await waitFor(() => expect(send).toHaveBeenCalledTimes(1))
    expect(send).toHaveBeenCalledWith(FOLLOW_UP)
  })

  it('submits a skipped question as skipped', async () => {
    show()
    press(SKIP_LABEL)
    press(SKIP_LABEL)
    press(SUBMIT_LABEL)
    await waitFor(() => expect(api.patch).toHaveBeenCalled())
    expect(api.patch.mock.calls[0][1].answers.every((answer: { skipped: boolean }) => answer.skipped)).toBe(true)
  })

  it('shows the answers that were there first on a 409, and sends nothing', async () => {
    api.patch.mockRejectedValue(Object.assign(new Error('HTTP 409'), { status: 409, body: { detail: 'Taken.', card: LOCKED_PART } }))
    const onStale = vi.fn()
    const send = show(PART, { onStale })
    answerBoth()
    press(SUBMIT_LABEL)

    expect(await screen.findByTestId('grill-me-locked')).toHaveTextContent('Hard stop')
    expect(onStale).toHaveBeenCalledTimes(1)
    expect(send).not.toHaveBeenCalled()
  })

  it('says a refusal and keeps what was filled in', async () => {
    api.patch.mockRejectedValue(Object.assign(new Error('HTTP 422'), { status: 422, body: { detail: 'Answer it, or skip it.' } }))
    show()
    answerBoth()
    press(SUBMIT_LABEL)
    expect(await screen.findByRole('alert')).toHaveTextContent('Answer it, or skip it.')
    expect(screen.getByRole('checkbox', { name: /Email/ })).toBeChecked()
  })

  it('offers a follow-up that could not go out again', async () => {
    const send = vi.fn().mockReturnValueOnce(false).mockReturnValue(true)
    show(PART, { send })
    answerBoth()
    press(SUBMIT_LABEL)
    fireEvent.click(await screen.findByRole('button', { name: SEND_AGAIN }))
    await waitFor(() => expect(send).toHaveBeenCalledTimes(2))
    expect(screen.queryByRole('button', { name: SEND_AGAIN })).toBeNull()
  })
})

describe('reading it', () => {
  it('draws markup and links as the text they are', () => {
    const typed = '<img src=x onerror=alert(1)> [here](https://x.test) <script>alert(1)</script>'
    const { container } = render(<GrillMeCard nameOf={nameOf} card={cardOf({
      ...LOCKED_PART, title: '<b>Bold</b>',
      answers: [{ question_id: 'overrun', selected_option_ids: [], other_text: typed, skipped: false }, LOCKED_PART.answers[1]],
    })} />)
    expect(screen.getByText(typed)).toBeTruthy()
    expect(screen.getByText('<b>Bold</b>')).toBeTruthy()
    expect(container.querySelector('img, script, a, b')).toBeNull()
  })

  it('shows a skipped answer, and nothing at all while open to someone who cannot answer', () => {
    const skipped = { question_id: 'overrun', selected_option_ids: [], other_text: null, skipped: true }
    show({ ...LOCKED_PART, answers: [skipped, LOCKED_PART.answers[1]] })
    expect(screen.getByText(LEFT_TO_AUTO)).toBeTruthy()
    cleanup()
    const { container } = render(<GrillMeCard card={cardOf(PART)} nameOf={nameOf} />)
    expect(container).toBeEmptyDOMElement()
  })
})

describe('under a reply in the chat', () => {
  function showReply(part: unknown) {
    const message = { id: MESSAGE_ID, role: 'assistant', content: '', parts: [{ type: 'text', text: 'Two decisions.' }, part] }
    render(<MessageWithReceipts chatId="c1" message={message as unknown as ChatMessage}
      setMessages={vi.fn() as never} regenerate={vi.fn()} />)
  }

  it('is locked after a reload', () => {
    showReply(LOCKED_PART)
    expect(screen.getByTestId('grill-me-locked')).toHaveTextContent('Answered by You')
  })

  it('sends the answers through the chat’s composer', async () => {
    const taken = vi.fn((event: Event) => event.preventDefault())
    window.addEventListener(REPLY_CHIP_EVENT, taken)
    showReply(PART)
    answerBoth()
    press(SUBMIT_LABEL)
    await waitFor(() => expect(taken).toHaveBeenCalledTimes(1))
    window.removeEventListener(REPLY_CHIP_EVENT, taken)
    expect((taken.mock.calls[0][0] as CustomEvent).detail).toEqual({ chatId: 'c1', text: FOLLOW_UP })
  })

  it('does not ask on a page with nowhere to send the answers', () => {
    const { container } = render(<ThreadGrillMe card={cardOf(PART)} chatId="c1" isReadonly />)
    expect(container).toBeEmptyDOMElement()
  })
})
