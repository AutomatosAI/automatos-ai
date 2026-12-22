/**
 * PRD-291 §4.11 (US-308, D25) — the Processing page's two buttons read the documents again through the one read the
 * Knowledge Base page makes (the `onRefreshDocuments` prop), and neither throws.
 */
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'

const start = vi.hoisted(() => ({ mutateAsync: vi.fn(), isLoading: false }))
const toastError = vi.hoisted(() => vi.fn())

vi.mock('framer-motion', () => ({
  motion: { div: ({ children }: { children?: ReactNode }) => <div>{children}</div> },
}))
vi.mock('sonner', () => ({ toast: { error: toastError, success: vi.fn() } }))
vi.mock('@/lib/logger', () => ({ logger: { error: vi.fn(), warn: vi.fn(), info: vi.fn(), debug: vi.fn() } }))
vi.mock('@/hooks/use-document-api', () => ({
  useProcessingQueue: () => ({ data: undefined }),
  useStartProcessing: () => start,
}))
vi.mock('@/hooks/use-processing-queue-websocket', () => ({
  useProcessingQueueWebSocket: () => ({ queueStatus: null, isConnected: true, lastUpdate: null, isLoading: false }),
}))
vi.mock('../processing/live-indicator', () => ({ LiveIndicator: () => null }))
vi.mock('../processing/processing-steps', () => ({ ProcessingSteps: () => null }))
vi.mock('../processing/live-progress-bar', () => ({ LiveProgressBar: () => null }))

import { DocumentProcessing } from '../document-processing'

const WAITING_DOCUMENT = { id: 'doc-1', name: 'report.pdf', file_type: 'pdf', size: 1048576, status: 'uploaded' }

function renderPage(onRefreshDocuments?: () => Promise<unknown>) {
  return render(
    <DocumentProcessing documents={[WAITING_DOCUMENT]} onDocumentSelect={vi.fn()} onRefreshDocuments={onRefreshDocuments} />,
  )
}

/** A promise the case settles by hand, to look at the page while the call is in flight. */
function deferred() {
  let resolve: (value?: unknown) => void = () => undefined
  const promise = new Promise((done) => {
    resolve = done
  })
  return { promise, resolve }
}

describe('DocumentProcessing buttons', () => {
  beforeEach(() => {
    start.mutateAsync = vi.fn().mockResolvedValue(undefined)
    start.isLoading = false
    toastError.mockClear()
  })
  afterEach(cleanup)

  it('Refresh reads the documents again', async () => {
    const refresh = vi.fn().mockResolvedValue(undefined)
    renderPage(refresh)
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /refresh/i }))
    })
    expect(refresh).toHaveBeenCalledTimes(1)
  })

  it('Refresh is disabled and says so while the read is in flight, and cannot be pressed twice', async () => {
    const pending = deferred()
    const refresh = vi.fn().mockReturnValue(pending.promise)
    renderPage(refresh)
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /refresh/i }))
    })
    const busy = screen.getByRole('button', { name: /refreshing/i })
    expect(busy).toBeDisabled()
    fireEvent.click(busy)
    expect(refresh).toHaveBeenCalledTimes(1)
    await act(async () => {
      pending.resolve()
    })
    expect(screen.getByRole('button', { name: /^refresh$/i })).toBeEnabled()
  })

  it('Refresh throws nothing when no re-read is passed, and tells the person when the read fails', async () => {
    renderPage(undefined)
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /refresh/i }))
    })
    cleanup()
    renderPage(vi.fn().mockRejectedValue(new Error('network')))
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /refresh/i }))
    })
    expect(toastError).toHaveBeenCalledWith('Could not refresh the documents')
  })

  it('Start calls its API for that document, then reads the documents again', async () => {
    const order: string[] = []
    start.mutateAsync = vi.fn().mockImplementation(async () => {
      order.push('start')
    })
    const refresh = vi.fn().mockImplementation(async () => {
      order.push('refresh')
    })
    renderPage(refresh)
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /start/i }))
    })
    expect(start.mutateAsync).toHaveBeenCalledWith('doc-1')
    expect(order).toEqual(['start', 'refresh'])
  })

  it('a failed Start throws nothing and does not read again (the hook tells the person)', async () => {
    start.mutateAsync = vi.fn().mockRejectedValue(new Error('boom'))
    const refresh = vi.fn().mockResolvedValue(undefined)
    renderPage(refresh)
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /start/i }))
    })
    expect(start.mutateAsync).toHaveBeenCalledTimes(1)
    expect(refresh).not.toHaveBeenCalled()
  })

  it('Start is disabled while its call is in flight', () => {
    start.isLoading = true
    renderPage(vi.fn())
    expect(screen.getByRole('button', { name: /start/i })).toBeDisabled()
  })
})
