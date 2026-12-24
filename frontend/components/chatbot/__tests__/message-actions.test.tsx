/** The buttons under a message: Regenerate is there only when the message is given it; the others do not depend on it. */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/lib/chat/api', () => ({ voteMessage: vi.fn() }))

import { MessageActions } from '../message-actions'

const REGENERATE = 'Regenerate response'
const reply = { chatId: 'c1', messageId: 'a1', role: 'assistant', content: 'Two meetings.' } as const

afterEach(cleanup)

describe('MessageActions', () => {
  it('asks again from the reply that was given Regenerate', () => {
    const regenerate = vi.fn()
    render(<MessageActions {...reply} regenerate={regenerate} />)
    fireEvent.click(screen.getByRole('button', { name: REGENERATE }))
    expect(regenerate).toHaveBeenCalledTimes(1)
  })

  it('leaves Regenerate out of an older reply, which can still be voted on', () => {
    render(<MessageActions {...reply} />)
    expect(screen.queryByRole('button', { name: REGENERATE })).toBeNull()
    expect(screen.getByRole('button', { name: 'Upvote response' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Downvote response' })).toBeInTheDocument()
  })
})
