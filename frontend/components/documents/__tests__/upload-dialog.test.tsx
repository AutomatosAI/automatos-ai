/**
 * PRD-315 4.12 — the upload dialog is the one way in, so it has all the Upload tab had: files dropped or chosen, and
 * what is supported. A file that fails leaves the dialog on its form: it never says the upload is complete.
 */
import type { ReactNode } from 'react'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const upload = vi.hoisted(() => ({ mutateAsync: vi.fn(), isLoading: false }))
vi.mock('framer-motion', () => ({
  motion: { div: ({ children }: { children?: ReactNode }) => <div>{children}</div> },
}))
vi.mock('@/hooks/use-document-api', () => ({ useUploadDocument: () => upload }))
vi.mock('../team-multi-select', () => ({ TeamMultiSelect: () => null }))

import { useDocumentUpload } from '../sections/use-document-upload'
import { UploadProviderModal } from '../upload-provider-modal'

function Dialog() {
  const { uploadFiles } = useDocumentUpload()
  return <UploadProviderModal open onClose={vi.fn()} onUpload={uploadFiles} />
}

const file = (name: string) => new File(['text'], name)
const drop = (...files: File[]) =>
  act(async () => {
    fireEvent.drop(screen.getByText('Drag and drop files here'), { dataTransfer: { files } })
  })

beforeEach(() => {
  upload.mutateAsync = vi.fn().mockResolvedValue({})
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the upload dialog', () => {
  it('takes files dropped on it or chosen, says which kinds, and where they are kept', () => {
    render(<Dialog />)
    expect(screen.getByRole('button', { name: 'Choose Files' })).toBeInTheDocument()
    expect(screen.getByText('Supports PDF, DOCX, TXT, MD, XLSX, CSV, JSON, XML')).toBeInTheDocument()
    expect(screen.getByText('Your documents are kept in Automatos storage')).toBeInTheDocument()
    expect(screen.queryByRole('radio')).toBeNull()
  })

  it('uploads each file dropped on it, one after another, and says when it is done', async () => {
    render(<Dialog />)
    await drop(file('a.pdf'), file('b.pdf'))
    expect(upload.mutateAsync.mock.calls.map(([sent]) => sent.file.name)).toEqual(['a.pdf', 'b.pdf'])
    expect(await screen.findByText('Upload Complete!')).toBeInTheDocument()
    expect(screen.getByText('Your documents have been uploaded to Automatos storage')).toBeInTheDocument()
  })

  it('does not say it is done when a file fails, and can be tried again', async () => {
    upload.mutateAsync = vi.fn().mockRejectedValue(new Error('The file is too large'))
    render(<Dialog />)
    await drop(file('a.pdf'), file('b.pdf'))
    await waitFor(() => expect(screen.getByRole('button', { name: 'Choose Files' })).toBeInTheDocument())
    expect(upload.mutateAsync).toHaveBeenCalledTimes(1)
    expect(screen.queryByText('Upload Complete!')).toBeNull()
  })
})
