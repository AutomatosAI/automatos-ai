// The chat composer (components/chatbot/multimodal-input.tsx, with composer-actions.tsx and composer-attachments.tsx)
// keeps what the browser specs, screen readers and the chat read from it: the box's placeholder (e2e/browser's
// CORE_COMPOSER), the hidden file picker, Attach files in the "+" menu that opens it and waits on uploads, the
// attachments strip (an upload under way named, an uploaded file removable) and Send carrying the attachments' ids.
// These names are its hooks. The menu's modes are in composer-menu.test.tsx, the picked agent's tools in
// agent-selector.test.tsx.
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import React from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const fixtures = vi.hoisted(() => ({ upload: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: { uploadAttachment: fixtures.upload } }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('../agent-selector', () => ({ AgentSelector: () => null }))

import { MultimodalInput } from '../multimodal-input'

const PLACEHOLDER = 'Send a message...'
const ACCEPTED = 'image/*,.pdf,.doc,.docx,.xls,.xlsx,.txt,.csv,.md,.json,.py,.js,.ts,.tsx'

interface UploadAnswer {
  readonly attachment_id: string
  readonly filename: string
  readonly mime: string
  readonly media_type: 'image' | 'document'
  readonly size_bytes: number
}

const NOTES: UploadAnswer = { attachment_id: 'att-1', filename: 'notes.pdf', mime: 'application/pdf', media_type: 'document', size_bytes: 4 }

afterEach(() => {
  cleanup()
  fixtures.upload.mockReset()
})

function draw(props: Partial<React.ComponentProps<typeof MultimodalInput>> = {}) {
  const sendMessage = vi.fn()
  const view = render(
    <MultimodalInput chatId="structure-test" status="ready" stop={vi.fn()} sendMessage={sendMessage} selectedVisibilityType="private" {...props} />,
  )
  const picker = view.container.querySelector<HTMLInputElement>('input[type="file"]')
  if (!picker) throw new Error('no file picker drawn')
  return { sendMessage, picker }
}

/** Attach files, in the menu the box's "+" opens (from the keyboard here). */
async function attachItem(): Promise<HTMLElement> {
  fireEvent.keyDown(screen.getByRole('button', { name: 'Attach files' }), { key: 'Enter' })
  return within(await screen.findByRole('menu')).getByRole('menuitem', { name: 'Attach files' })
}

function pick(picker: HTMLInputElement, name: string): void {
  fireEvent.change(picker, { target: { files: [new File(['note'], name, { type: 'application/pdf' })] } })
}

describe('the composer keeps its hooks', () => {
  it('draws the box, the hidden picker Attach files opens, and Send', async () => {
    const { picker } = draw()
    expect(screen.getByPlaceholderText(PLACEHOLDER).tagName).toBe('TEXTAREA')
    expect(picker).toHaveClass('hidden')
    expect(picker.multiple).toBe(true)
    expect(picker.getAttribute('accept')).toBe(ACCEPTED)
    expect(screen.getByRole('button', { name: 'Send message' })).toHaveAttribute('type', 'submit')
    const opened = vi.spyOn(picker, 'click').mockImplementation(() => undefined)
    const attach = await attachItem()
    act(() => {
      fireEvent.click(attach)
    })
    expect(opened).toHaveBeenCalledOnce()
  })

  it('names an upload under way, then shows the file, removable, and Send carries its id', async () => {
    let finish: (answer: UploadAnswer) => void = () => undefined
    fixtures.upload.mockImplementation(() => new Promise<UploadAnswer>((resolve) => { finish = resolve }))
    const { picker, sendMessage } = draw()
    pick(picker, NOTES.filename)
    expect(screen.getByText('(uploading…)')).toBeInTheDocument()
    const attach = await attachItem()
    expect(attach).toHaveAttribute('aria-disabled', 'true')
    fireEvent.keyDown(attach, { key: 'Escape' })
    await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())
    act(() => finish(NOTES))
    expect(await screen.findByRole('button', { name: 'Remove attachment' })).toBeInTheDocument()
    expect(screen.queryByText('(uploading…)')).toBeNull()
    expect(screen.getByText(NOTES.filename)).toBeInTheDocument()

    fireEvent.change(screen.getByPlaceholderText(PLACEHOLDER), { target: { value: 'Summarise it' } })
    fireEvent.click(screen.getByRole('button', { name: 'Send message' }))
    expect(sendMessage).toHaveBeenCalledWith({
      role: 'user',
      content: 'Summarise it',
      attachment_ids: [NOTES.attachment_id],
      parts: [
        { type: 'file', filename: NOTES.filename, mediaType: 'application/octet-stream', attachment_id: NOTES.attachment_id },
        { type: 'text', text: 'Summarise it' },
      ],
    })
    expect(screen.queryByText(NOTES.filename)).toBeNull()
  })

  it('takes an uploaded file away on Remove attachment', async () => {
    fixtures.upload.mockResolvedValue(NOTES)
    const { picker } = draw()
    pick(picker, NOTES.filename)
    fireEvent.click(await screen.findByRole('button', { name: 'Remove attachment' }))
    expect(screen.queryByText(NOTES.filename)).toBeNull()
  })
})
