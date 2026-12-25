/** Send and Reply go through the API, and a draft that did not leave stays open with the reason. */
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ post: vi.fn() }))
const toastMock = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn(), info: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: toastMock }))

import type { EmailFull } from '../../types'
import { EmailWidget } from '../index'
import { NOT_SENT, SEND_UNCONFIRMED } from '../send-email'

const RECEIVED: EmailFull = {
  id: 'msg/1',
  threadId: 'thread-1',
  from: { email: 'ana@example.com', name: 'Ana' },
  to: [{ email: 'me@example.com' }],
  subject: 'October invoice',
  snippet: 'Please find',
  body: 'Please find the invoice attached.',
  date: '2026-01-05T10:00:00Z',
  isRead: true,
  hasAttachments: false,
}

const draw = (replyTo?: EmailFull) =>
  render(
    <EmailWidget
      id="w1"
      title="Emails"
      data={{ mode: 'compose', emails: [], replyTo }}
      metadata={{ source: { type: 'tool', name: 'Gmail' }, createdAt: new Date(0) }}
    />
  )
const type = (placeholder: string, value: string) =>
  fireEvent.change(screen.getByPlaceholderText(placeholder), { target: { value } })
const writeNew = () => {
  type('recipient@example.com', 'ana@example.com, bo@example.com')
  type('Subject', 'Hello')
  type('Write your message...', 'See you Monday')
}
const send = () => fireEvent.click(screen.getByRole('button', { name: 'Send' }))

beforeEach(() => {
  vi.clearAllMocks()
  api.post.mockReset().mockResolvedValue({ success: true })
})

describe('Send', () => {
  it('sends a new email as written and only then says so', async () => {
    draw()
    writeNew()
    expect(api.post).not.toHaveBeenCalled()
    send()

    await waitFor(() => expect(toastMock.success).toHaveBeenCalledWith('Email sent'))
    expect(api.post).toHaveBeenCalledTimes(1)
    expect(api.post).toHaveBeenCalledWith('/api/emails', {
      to: ['ana@example.com', 'bo@example.com'],
      cc: undefined,
      bcc: undefined,
      subject: 'Hello',
      body: 'See you Monday',
    })
    await waitFor(() => expect(screen.queryByPlaceholderText('Subject')).toBeNull())
  })

  it.each([
    ['the provider refuses it', () => Promise.resolve({ success: false, error: 'Gmail is not connected' }), NOT_SENT, 'Gmail is not connected'],
    ['the API refuses it', () => Promise.reject(Object.assign(new Error('Editors only'), { status: 403 })), NOT_SENT, 'Editors only'],
    ['the connection drops', () => Promise.reject(new TypeError('Failed to fetch')), SEND_UNCONFIRMED, expect.stringContaining('Sent folder')],
  ])('keeps the draft and shows the failure when %s', async (_when, answer, title, description) => {
    api.post.mockImplementationOnce(answer)
    draw()
    writeNew()
    send()

    await waitFor(() => expect(toastMock.error).toHaveBeenCalledWith(title, { description }))
    expect(toastMock.success).not.toHaveBeenCalled()
    expect(screen.getByPlaceholderText('Write your message...')).toHaveValue('See you Monday')
    expect(screen.getByPlaceholderText('recipient@example.com')).toHaveValue('ana@example.com, bo@example.com')
  })

  it('asks for a message before it sends an empty one', async () => {
    draw()
    type('recipient@example.com', 'ana@example.com')
    type('Subject', 'Hello')
    send()

    await waitFor(() => expect(toastMock.error).toHaveBeenCalledWith(NOT_SENT, { description: 'Write a message first.' }))
    expect(api.post).not.toHaveBeenCalled()
  })
})

describe('Reply', () => {
  it('answers the email it was opened from', async () => {
    draw(RECEIVED)
    type('Write your message...', 'Thank you, Ana')
    send()

    await waitFor(() => expect(toastMock.success).toHaveBeenCalledTimes(1))
    expect(api.post).toHaveBeenCalledWith('/api/emails/msg%2F1/reply', {
      body: 'Thank you, Ana',
      cc: undefined,
      bcc: undefined,
      thread_id: 'thread-1',
      recipient_email: 'ana@example.com',
    })
  })

  it.each(['RE: October invoice', 're: Re: October invoice'])('stays in the thread of "%s"', async (subject) => {
    draw({ ...RECEIVED, subject })
    type('Write your message...', 'Thank you, Ana')
    send()

    await waitFor(() => expect(toastMock.success).toHaveBeenCalledTimes(1))
    expect(api.post).toHaveBeenCalledWith('/api/emails/msg%2F1/reply', expect.objectContaining({ body: 'Thank you, Ana' }))
  })

  it('sends to the people in the form when they were changed', async () => {
    draw(RECEIVED)
    type('recipient@example.com', 'accounts@example.com')
    type('Write your message...', 'For you')
    send()

    await waitFor(() => expect(toastMock.success).toHaveBeenCalledTimes(1))
    expect(api.post).toHaveBeenCalledWith(
      '/api/emails',
      expect.objectContaining({ to: ['accounts@example.com'], subject: 'Re: October invoice', body: 'For you' })
    )
  })
})
