/** A sentence typed on another page arrives in the chat box, unsent, once, and never over what is there. */
import { StrictMode, useState } from 'react'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/lib/api-client', () => ({ apiClient: { uploadAttachment: vi.fn() } }))
vi.mock('@/components/chatbot/agent-selector', () => ({ AgentSelector: () => null }))

import { MultimodalInput } from '@/components/chatbot/multimodal-input'
import { leaveWordsForAuto, useWordsForAuto } from '../words-for-auto'

function Box({ start = '' }: { readonly start?: string }) {
  const [text, setText] = useState(start)
  useWordsForAuto(text, setText)
  return <input aria-label="Message" value={text} onChange={(event) => setText(event.target.value)} />
}
const words = () => screen.getByLabelText<HTMLInputElement>('Message').value

afterEach(() => {
  cleanup()
  leaveWordsForAuto('')
})

describe('words left for Auto', () => {
  it('are in the next chat box, also in strict mode', () => {
    leaveWordsForAuto('  Email the ops team  ')
    render(<StrictMode><Box /></StrictMode>)
    expect(words()).toBe('Email the ops team')
  })

  it('never replace what is typed there already', () => {
    leaveWordsForAuto('Email the ops team')
    render(<Box start="Half a thought" />)
    expect(words()).toBe('Half a thought')
  })

  it('are still there for the next box when this one goes away unsent, and gone once changed', () => {
    leaveWordsForAuto('Email the ops team')
    render(<Box />).unmount()
    const second = render(<Box />)
    expect(words()).toBe('Email the ops team')
    fireEvent.change(screen.getByLabelText('Message'), { target: { value: '' } })
    second.unmount()
    render(<Box />)
    expect(words()).toBe('')
  })

  it("arrive in the chat's own box, and are not sent", () => {
    const send = vi.fn()
    leaveWordsForAuto('Email the ops team')
    render(<MultimodalInput chatId="c-1" status="ready" stop={vi.fn()} sendMessage={send} selectedVisibilityType="private" />)
    expect(screen.getByPlaceholderText<HTMLTextAreaElement>('Send a message...').value).toBe('Email the ops team')
    expect(send).not.toHaveBeenCalled()
  })
})
